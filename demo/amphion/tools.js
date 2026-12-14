export const tools = [
  {
    name: 'get_time',
    description: 'Get the current local time.',
    parameters: { type: 'object', properties: {} },
  },
  {
    name: 'roll_dice',
    description: 'Roll a six-sided die once when asked for a roll, reroll or random number.',
    parameters: { type: 'object', properties: {} },
  },
];

export const instructions =
  'You are a friendly voice assistant. Answer the latest question briefly. Use answer for normal conversation. Report a tool result exactly once, then listen.';

export function requestsRoll(text) {
  if (
    /\b(?:stop|cancel|why|explain|previous|last|already|never|not|don['’]?t|did|was|how|what (?:does|is (?:a|the|that) roll|is a random number))\b/i.test(
      text
    )
  )
    return false;
  return /\b(?:re-?roll|roll|(?:throw|toss) (?:a |the )?(?:die|dice)|(?:lucky|random) number|try again|one more time)\b/i.test(
    text
  );
}

export function rollGuard(timeout = 1200) {
  const requests = new Map();
  function ticket(id) {
    if (!requests.has(id)) {
      if (requests.size >= 16) requests.delete(requests.keys().next().value);
      requests.set(id, Promise.withResolvers());
    }
    return requests.get(id);
  }
  return {
    confirm(id, allowed) {
      ticket(id).resolve(allowed);
    },
    async allow(name, id) {
      if (name !== 'roll_dice') return true;
      if (!id) return false;
      const request = ticket(id);
      if (request.used) return false;
      request.used = true;
      const timer = setTimeout(() => request.resolve(false), timeout);
      const allowed = await request.promise;
      clearTimeout(timer);
      return allowed;
    },
  };
}

export function execute(name) {
  if (name === 'get_time')
    return new Date().toLocaleTimeString('en-US', { hour: 'numeric', minute: '2-digit' });
  if (name === 'roll_dice') return String(1 + Math.floor(Math.random() * 6));
  throw new Error('Unknown tool');
}
