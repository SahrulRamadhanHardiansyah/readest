/**
 * Some OpenAI-compatible gateways ignore (or default to) streaming and answer a
 * plain request with an SSE body: `{"choices":[...]}data: [DONE]`, a chunk
 * stream, or a completion wrapped in `: keep-alive` remarks. The AI SDK parses
 * the body strictly and reports every one of those as a bare
 * "Invalid JSON response" with no clue what the server said, so the body is
 * repaired here before the SDK sees it.
 */

type Json = Record<string, unknown>;

const BOM = /^\uFEFF/;

/** First 200 chars of a body, for errors the user can act on. */
export const bodySnippet = (text: string) => text.trim().slice(0, 200);

const parseJson = (text: string): Json | undefined => {
  try {
    const value: unknown = JSON.parse(text);
    return typeof value === 'object' && value !== null ? (value as Json) : undefined;
  } catch {
    return undefined;
  }
};

/** The outermost `{...}` of a body that carries text around its JSON. */
const extractObject = (text: string): string | undefined => {
  const start = text.indexOf('{');
  const end = text.lastIndexOf('}');
  return start >= 0 && end > start ? text.slice(start, end + 1) : undefined;
};

/** Message content, flattened: some gateways answer with an array of text parts. */
const contentText = (content: unknown): string => {
  if (typeof content === 'string') return content;
  if (!Array.isArray(content)) return '';
  return content
    .map((part) => {
      const p = part as { type?: string; text?: string } | null;
      return p?.type === 'text' && typeof p.text === 'string' ? p.text : '';
    })
    .join('');
};

const stringOf = (value: unknown, fallback: string) =>
  typeof value === 'string' ? value : fallback;

const choicesOf = (body: Json): Json[] =>
  Array.isArray(body['choices']) ? (body['choices'] as Json[]) : [];

/** Joins `data:` chunk deltas into one completion, the shape the SDK validates. */
const assembleChunks = (chunks: Json[], model: string): Json => {
  const first = chunks[0] ?? {};
  let content = '';
  let reasoning = '';
  let finish: string | null = 'stop';
  let usage: unknown;
  for (const chunk of chunks) {
    for (const choice of choicesOf(chunk)) {
      const delta = (choice['delta'] ?? choice['message']) as Json | undefined;
      content += contentText(delta?.['content']);
      if (typeof delta?.['reasoning_content'] === 'string') reasoning += delta['reasoning_content'];
      if (typeof choice['finish_reason'] === 'string') finish = choice['finish_reason'];
    }
    usage ??= chunk['usage'];
  }
  return {
    id: stringOf(first['id'], 'fallback-id'),
    object: 'chat.completion',
    created: typeof first['created'] === 'number' ? first['created'] : 0,
    model: stringOf(first['model'], model),
    choices: [
      {
        index: 0,
        message: { role: 'assistant', content, ...(reasoning ? { reasoning_content: reasoning } : {}) },
        finish_reason: finish,
      },
    ],
    ...(usage ? { usage } : {}),
  };
};

/** Fills in the fields the SDK's schema requires but a loose gateway may omit. */
const normalizeShape = (body: Json, model: string): Json => {
  const choice = choicesOf(body)[0];
  const message = (choice?.['message'] ?? {}) as Json;
  const content = contentText(message['content']);
  const reasoning = message['reasoning_content'] ?? message['reasoning'];
  return {
    ...body,
    id: stringOf(body['id'], 'fallback-id'),
    object: stringOf(body['object'], 'chat.completion'),
    created: typeof body['created'] === 'number' ? body['created'] : 0,
    model: stringOf(body['model'], model),
    choices: [
      {
        ...choice,
        index: typeof choice?.['index'] === 'number' ? choice['index'] : 0,
        message: {
          ...message,
          role: 'assistant',
          content,
          ...(typeof reasoning === 'string' && reasoning ? { reasoning_content: reasoning } : {}),
        },
        finish_reason: stringOf(choice?.['finish_reason'], 'stop'),
      },
    ],
  };
};

/**
 * Repairs one chat-completions body into the strict shape the SDK validates.
 * Returns undefined when the text holds no completion at all (HTML error page,
 * plain-text proxy error), so the caller can report the status instead.
 */
export const normalizeOpenAIResponse = (text: string, model: string): string | undefined => {
  // `data: [DONE]` and `: keep-alive` remarks are not part of any JSON body.
  const withoutMarks = text
    .replace(BOM, '')
    .replace(/^[ \t]*:.*$/gm, '')
    .replace(/^[ \t]*data:[ \t]*\[DONE\][ \t]*$/gm, '');
  const cleaned = withoutMarks.trim();
  if (!cleaned) return undefined;

  const whole = parseJson(cleaned) ?? parseJson(extractObject(cleaned) ?? '');
  if (whole) {
    // An error envelope is passed through: the SDK reads its message.
    if (whole['error'] && choicesOf(whole).length === 0) return JSON.stringify(whole);
    if (choicesOf(whole).length === 0) return undefined;
    return JSON.stringify(normalizeShape(whole, model));
  }

  // Real SSE: every `data:` payload is a chunk or a whole completion.
  const chunks = withoutMarks
    .split(/\r?\n/)
    .filter((line) => line.startsWith('data:'))
    .map((line) => parseJson(line.slice(5).trim()))
    .filter((chunk): chunk is Json => !!chunk);
  if (chunks.length === 0) return undefined;
  const isStream = chunks.some((chunk) => choicesOf(chunk).some((choice) => 'delta' in choice));
  if (!isStream && chunks.length === 1) return JSON.stringify(normalizeShape(chunks[0]!, model));
  return JSON.stringify(assembleChunks(chunks, model));
};

/**
 * Wraps a fetch so chat-completions bodies go through
 * {@link normalizeOpenAIResponse}. Streaming requests are left alone (the SDK
 * wants the raw event stream), as are endpoints we do not parse.
 */
export const withNormalizedResponses =
  (inner: typeof fetch, model: string): typeof fetch =>
  async (input, init) => {
    const response = await inner(input, init);
    const url =
      typeof input === 'string' ? input : input instanceof URL ? input.href : (input as Request).url;
    if (!url.includes('/chat/completions')) return response;
    // The caller asked for events; leave the stream intact.
    if (typeof init?.body === 'string' && init.body.includes('"stream":true')) return response;

    const text = await response.text();
    const headers = { 'content-type': 'application/json' };
    const normalized = normalizeOpenAIResponse(text, model);
    if (normalized) return new Response(normalized, { status: response.status, headers });
    if (!response.ok) {
      // Not JSON at all (HTML error page, proxy text): keep an envelope the SDK
      // turns into an APICallError that names the status and the body.
      const error = { error: { message: `${response.status} ${bodySnippet(text)}`, type: 'api_error' } };
      return new Response(JSON.stringify(error), { status: response.status, headers });
    }
    throw new Error(
      `Unexpected ${response.status} response from ${url} (expected JSON): ${bodySnippet(text)}`,
    );
  };
