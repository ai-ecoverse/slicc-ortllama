export const tools = [
  {
    name: 'get_time',
    description: 'Get the current local time.',
    parameters: { type: 'object', properties: {} },
  },
  {
    name: 'roll_dice',
    description: 'Roll a six-sided die.',
    parameters: { type: 'object', properties: {} },
  },
];

export const instructions =
  'You are a voice assistant. Select the most appropriate function for each request. Use answer for ordinary conversation.';

export function execute(name) {
  if (name === 'get_time')
    return new Date().toLocaleTimeString('en-US', { hour: 'numeric', minute: '2-digit' });
  if (name === 'roll_dice') return String(1 + Math.floor(Math.random() * 6));
  throw new Error('Unknown tool');
}
