const words =
  /'(?:s|t|re|ve|m|ll|d)|[^\r\n\p{L}\p{N}]?\p{L}+|\p{N}| ?[^\s\p{L}\p{N}]+[\r\n]*|\s*[\r\n]+|\s+(?!\S)|\s+/giu;
let extra = 256;
const alphabet = Array.from({ length: 256 }, (_, b) =>
  String.fromCharCode(b < 33 || (b > 126 && b < 161) || b === 173 ? extra++ : b)
);
const bytes = new Map(alphabet.map((char, b) => [char, b]));
const encoder = new TextEncoder();

export function vocabulary(tokens, pad) {
  const ranks = new Map(tokens.slice(0, pad).map((token, id) => [token, id]));
  function merge(word) {
    const parts = Array.from(encoder.encode(word), (b) => alphabet[b]);
    while (parts.length > 1) {
      let best = pad;
      let at = -1;
      for (let i = 1; i < parts.length; i++) {
        const rank = ranks.get(parts[i - 1] + parts[i]);
        if (rank < best) {
          best = rank;
          at = i - 1;
        }
      }
      if (at < 0) break;
      parts.splice(at, 2, tokens[best]);
    }
    return parts.map((part) => ranks.get(part));
  }
  return {
    close: tokens.indexOf('</tool_call>'),
    encode: (text) => (text.match(words) ?? []).flatMap(merge),
    decoder() {
      const utf8 = new TextDecoder();
      return (id) => {
        if (id === undefined) return utf8.decode();
        if (id >= pad) return '';
        return utf8.decode(
          Uint8Array.from(tokens[id], (char) => bytes.get(char)),
          { stream: true }
        );
      };
    },
  };
}

export function message(config, vocab, role, content) {
  return [config.header[0], ...vocab.encode(`${role}\n${content}`), config.end];
}

export function prompt(config, vocab, tools, instructions) {
  const base = instructions ? message(config, vocab, 'system', instructions) : config.prompt;
  if (!tools.length) return base;
  const schemas = tools.map((fn) => JSON.stringify({ type: 'function', function: fn }));
  const block = `You are provided with the following tools:\n\n<tools>\n${schemas.join('\n')}\n</tools>`;
  return [...message(config, vocab, 'system', block), ...base];
}

export function fixedCalls(vocab, tools) {
  if (!tools.length || tools.some((tool) => Object.keys(tool.parameters.properties).length)) return;
  return tools.map(({ name }) => [...vocab.encode(`<function=${name}></function>`), vocab.close]);
}

export function parseCall(raw, tools) {
  const match = /^<function=([\w-]+)>([\s\S]*)<\/function>$/.exec(raw.trim());
  const tool = match && tools.find((fn) => fn.name === match[1]);
  if (!tool) return null;
  const args = new Map();
  let body = match[2].trim();
  while (body) {
    const pair = /^<parameter=([\w-]+)>([^<]*)<\/parameter>/.exec(body);
    if (!pair || args.has(pair[1])) return null;
    const [, name, value] = pair;
    const properties = tool.parameters.properties;
    if (!Object.hasOwn(properties, name)) return null;
    const allowed = properties[name].enum;
    if (allowed && !allowed.includes(value.trim())) return null;
    args.set(name, value.trim());
    body = body.slice(pair[0].length).trim();
  }
  if (tool.parameters.required?.some((key) => !args.has(key))) return null;
  return { name: tool.name, arguments: Object.fromEntries(args) };
}

export function toolOptions(vocab, tools, routeTools) {
  const choices = fixedCalls(vocab, tools);
  const routing = routeTools && choices;
  const definitions = routing
    ? [
        ...tools,
        {
          name: 'answer',
          description: 'Give a normal spoken response to any other request.',
          parameters: { type: 'object', properties: {} },
        },
      ]
    : tools;
  const routes = routing && fixedCalls(vocab, definitions);
  return { choices, routes, definitions };
}

export async function decodeCall(graphs, config, vocab, tools, choices) {
  const { tool, pad } = config;
  const read = vocab.decoder();
  let raw = '';
  let id = tool;
  let call;
  let paths = choices;
  for (let i = 0; i < 96; i++) {
    const { token } = await graphs.step(id, { allowed: paths?.map((ids) => ids[i]) });
    paths = paths?.filter((ids) => ids[i] === token);
    if (token === vocab.close) {
      call = parseCall(raw + read(), tools);
      break;
    }
    if (token >= pad) break;
    raw += read(token);
    id = token;
  }
  await graphs.step(vocab.close, { skip: true });
  return { call, raw };
}
