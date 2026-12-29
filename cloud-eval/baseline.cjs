// Only the pinned public backend's exported strategy and referee are used.
const { createInterface } = require('node:readline');
const { performance } = require('node:perf_hooks');
const { newGame, act } = require('/opt/baseline/index.js');
const { choosePlay } = require('/opt/baseline/strategy.js');
const { deck, rankOf, sorted } = require('/opt/baseline/cards.js');

const rankValue = rank => rank < 12 ? rank + 3 : [17, 20, 30][rank - 12];
const value = card => rankValue(rankOf(card));
let game;

function snapshot() {
  return { turn: game.turn, done: game.phase === 'settled', winner: game.winner,
    counts: game.hands.map(h => h.length), scores: game.scores };
}

function command(request) {
  if (request.command === 'reset') {
    const groups = new Map();
    for (const card of deck) {
      const rank = value(card);
      if (!groups.has(rank)) groups.set(rank, []);
      groups.get(rank).push(card);
    }
    const physical = cards => cards.map(rank => {
      const card = groups.get(rank)?.pop();
      if (!card) throw new Error('invalid full deck');
      return card;
    });
    game = newGame([false, false, false], 0);
    game.hands = [request.deal.first, request.deal.second, request.deal.third].map(h => sorted(physical(h)));
    game.kitty = physical(request.deal.bottom);
    game.turn = 0;
    for (const bid of [1, 0, 0]) act(game, game.turn, 'bid', { bid }, 1);
    for (const seat of [0, 1, 2]) act(game, seat, 'double', { factor: 1 }, 2);
    return snapshot();
  }
  if (request.command === 'choose') {
    const seat = game.turn;
    const played = game.events.flatMap(event => event.cards ?? []);
    const start = performance.now();
    const cards = choosePlay(game.hands[seat], {
      seat, landlord: game.landlord, counts: game.hands.map(h => h.length),
      target: game.target, kitty: game.kitty, played,
    });
    return { action: cards.map(value), elapsed_ms: performance.now() - start };
  }
  if (request.command === 'commit') {
    if (request.seat !== game.turn) throw new Error('wrong acting seat');
    const available = [...game.hands[game.turn]];
    const cards = request.action.map(rank => {
      const index = available.findIndex(card => value(card) === rank);
      if (index < 0) throw new Error('card not owned');
      return available.splice(index, 1)[0];
    });
    act(game, game.turn, cards.length ? 'play' : 'pass', { cards }, game.deadline - 1);
    return snapshot();
  }
  throw new Error('unknown bridge command');
}

createInterface({ input: process.stdin, crlfDelay: Infinity }).on('line', line => {
  try { process.stdout.write(JSON.stringify({ ok: true, ...command(JSON.parse(line)) }) + '\n'); }
  catch (error) { process.stdout.write(JSON.stringify({ ok: false, error: String(error.message) }) + '\n'); }
});
