// @vitest-environment node
import { describe, it, expect, vi } from 'vitest';
import {
  normalizeOpenAIResponse,
  withNormalizedResponses,
} from '@/services/ai/utils/normalizeOpenAIResponse';

const MODELS = 'arxpay/deepseek-v4.1-flash';

/** The shape OpenCode's free tier answers with: strict JSON, nothing to fix. */
const strictBody = JSON.stringify({
  id: 'gw-4487c88aefc6-317666f',
  object: 'chat.completion',
  created: 1797936960,
  model: 'deepseek-v4.1-flash-free',
  choices: [
    { index: 0, message: { role: 'assistant', content: 'Halo dunia' }, finish_reason: 'stop' },
  ],
  usage: { prompt_tokens: 1364, completion_tokens: 152, total_tokens: 1516 },
});

/**
 * The shape custom providers answer with when they stream by default: a whole
 * completion under an event-stream content type, terminated by `data: [DONE]`.
 * This is the body that produced "Invalid JSON response" on device.
 */
const sseWrappedBody =
  '{"id":"resp_2607a3ecd06d4ffdbb4f7ce2e48f70a2","object":"chat.completion",' +
  '"created":1797937313,"model":"deepseek-v4.1-flash","choices":[{"index":0,"message":' +
  '{"role":"assistant","content":"Rubah cokelat yang cepat.","reasoning_content":"Simple."},' +
  '"finish_reason":"stop"}],"usage":{"prompt_tokens":484,"completion_tokens":152}}' +
  'data: [DONE]\n\n';

/** Real deltas: three content chunks, some of them reasoning-only. */
const deltaStream =
  ': keep-alive\n\n' +
  'data: {"id":"c1","object":"chat.completion.chunk","created":1,"model":"m","choices":[{"index":0,"delta":{"role":"assistant"},"finish_reason":null}]}\n\n' +
  'data: {"id":"c1","object":"chat.completion.chunk","created":1,"model":"m","choices":[{"index":0,"delta":{"reasoning_content":"think"},"finish_reason":null}]}\n\n' +
  'data: {"id":"c1","object":"chat.completion.chunk","created":1,"model":"m","choices":[{"index":0,"delta":{"content":"Hello "},"finish_reason":null}]}\n\n' +
  'data: {"id":"c1","object":"chat.completion.chunk","created":1,"model":"m","choices":[{"index":0,"delta":{"content":"world"},"finish_reason":"stop"}]}\n\n' +
  'data: {"id":"c1","object":"chat.completion.chunk","created":1,"model":"m","choices":[],"usage":{"total_tokens":9}}\n\n' +
  'data: [DONE]\n\n';

/** A loose gateway: BOM, no id/object/created, content as text parts. */
const looseBody =
  '\uFEFF' +
  JSON.stringify({
    model: 'loose-model',
    choices: [
      {
        message: { content: [{ type: 'text', text: 'Halo ' }, { type: 'text', text: 'dunia' }] },
      },
    ],
  });

interface Completion {
  id: string;
  object: string;
  created: number;
  model: string;
  usage?: Record<string, unknown>;
  error: { message: string; code?: string };
  choices: [
    {
      index: number;
      finish_reason: string;
      message: { role: string; content: string; reasoning_content?: string };
    },
  ];
}

const parse = (json: string | undefined) => JSON.parse(json!) as Completion;

describe('normalizeOpenAIResponse', () => {
  it('passes a strict completion through unchanged', () => {
    const out = parse(normalizeOpenAIResponse(strictBody, MODELS));
    expect(out.id).toBe('gw-4487c88aefc6-317666f');
    expect(out.choices[0].message.content).toBe('Halo dunia');
    expect(out.choices[0].finish_reason).toBe('stop');
    expect(out.usage).toEqual({ prompt_tokens: 1364, completion_tokens: 152, total_tokens: 1516 });
  });

  it('unwraps a completion followed by the SSE terminator', () => {
    const out = parse(normalizeOpenAIResponse(sseWrappedBody, MODELS));
    expect(out.object).toBe('chat.completion');
    expect(out.choices[0].message.content).toBe('Rubah cokelat yang cepat.');
    expect(out.choices[0].message.reasoning_content).toBe('Simple.');
    expect(out.choices[0].finish_reason).toBe('stop');
  });

  it('joins delta chunks into one completion, ignoring keep-alive and [DONE]', () => {
    const out = parse(normalizeOpenAIResponse(deltaStream, MODELS));
    expect(out.choices[0].message.content).toBe('Hello world');
    expect(out.choices[0].message.reasoning_content).toBe('think');
    expect(out.choices[0].finish_reason).toBe('stop');
    expect(out.usage).toEqual({ total_tokens: 9 });
  });

  it('strips a BOM and fills the fields the schema requires', () => {
    const out = parse(normalizeOpenAIResponse(looseBody, MODELS));
    expect(out.id).toBe('fallback-id');
    expect(out.object).toBe('chat.completion');
    expect(out.created).toBe(0);
    expect(out.model).toBe('loose-model');
    expect(out.choices[0].message).toMatchObject({
      role: 'assistant',
      content: 'Halo dunia',
    });
    expect(out.choices[0].finish_reason).toBe('stop');
  });

  it('returns undefined for a body that is not a completion', () => {
    expect(normalizeOpenAIResponse('<html><body>502 Bad Gateway</body></html>', MODELS)).toBeUndefined();
    expect(normalizeOpenAIResponse('', MODELS)).toBeUndefined();
  });

  it('passes an error envelope through so its message survives', () => {
    const body = JSON.stringify({ error: { message: 'No active credentials', code: 'model_not_found' } });
    expect(parse(normalizeOpenAIResponse(body, MODELS))).toEqual({
      error: { message: 'No active credentials', code: 'model_not_found' },
    });
});
});

describe('withNormalizedResponses', () => {
  const wrap = (status: number, body: string, contentType: string) => {
    const inner = vi.fn(async () => new Response(body, { status, headers: { 'content-type': contentType } }));
    return { inner, fetch: withNormalizedResponses(inner as unknown as typeof fetch, MODELS) };
  };
  const chatInit = (body: unknown) => ({
    method: 'POST',
    body: JSON.stringify(body),
  });

  it('repairs an event-stream body the SDK could not parse', async () => {
    const { fetch } = wrap(200, sseWrappedBody, 'text/event-stream');
    const res = await fetch('https://gw.example.com/v1/chat/completions', chatInit({ model: MODELS }));
    expect(res.status).toBe(200);
    expect(res.headers.get('content-type')).toBe('application/json');
    expect(parse(await res.text()).choices[0].message.content).toBe('Rubah cokelat yang cepat.');
  });

  it('asks for a non-streaming reply and leaves real streams alone', async () => {
    const { inner, fetch } = wrap(200, deltaStream, 'text/event-stream');
    const res = await fetch('https://gw.example.com/v1/chat/completions', chatInit({ model: MODELS, stream: true }));
    expect(inner).toHaveBeenCalledTimes(1);
    expect(await res.text()).toBe(deltaStream);
  });

  it('does not touch endpoints it does not parse', async () => {
    const { fetch } = wrap(200, '{"data":[{"id":"m"}]}', 'application/json');
    const res = await fetch('https://gw.example.com/v1/models');
    expect(await res.text()).toBe('{"data":[{"id":"m"}]}');
  });

  it('turns an HTML error page into an error that names the status and the body', async () => {
    const { fetch } = wrap(502, '<html>502 Bad Gateway</html>', 'text/html');
    const res = await fetch('https://gw.example.com/v1/chat/completions', chatInit({ model: MODELS }));
    expect(res.status).toBe(502);
    const body = parse(await res.text());
    expect(body.error.message).toContain('502');
    expect(body.error.message).toContain('Bad Gateway');
  });

  it('throws with the status and a body snippet when a 200 is not a completion', async () => {
    const { fetch } = wrap(200, 'upstream exploded', 'text/plain');
    await expect(
      fetch('https://gw.example.com/v1/chat/completions', chatInit({ model: MODELS })),
    ).rejects.toThrow(/200.*upstream exploded/s);
  });
});
