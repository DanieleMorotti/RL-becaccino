// Plays random hands with the real TypeScript engine and dumps them as JSON lines.
// Used to verify that the Python simulator implements exactly the same rules.
//   npx tsx rl/bridge/gen_games.ts 2000 > games.jsonl
import {
  chooseBriscola,
  createLocalMatch,
  getCurrentPlayerId,
  getLegalCards,
  playCard,
  resolveTrick,
} from "../../src/lib/becaccinoEngine";

const SUITS = ["CUPS", "COINS", "CLUBS", "SWORDS"];
const count = Number(process.argv[2] ?? 1000);

for (let g = 0; g < count; g += 1) {
  let match = createLocalMatch("x", 31);
  const order = match.room.playerOrder;
  const hands = order.map((id) => [...match.players.find((p) => p.id === id)!.hand]);
  const chooser = match.room.briscolaChooserIndex;
  const trump = SUITS[Math.floor(Math.random() * 4)];
  match = chooseBriscola(match, match.room.briscolaChooserId, trump);
  const plays: { seat: number; card: string; legal: string[] }[] = [];
  const winners: number[] = [];
  while (match.room.phase === "playing") {
    const pid = getCurrentPlayerId(match)!;
    const legal = getLegalCards(match, pid);
    const card = legal[Math.floor(Math.random() * legal.length)];
    plays.push({ seat: order.indexOf(pid), card, legal: [...legal].sort() });
    match = playCard(match, pid, card);
    if (match.room.phase === "trick_end") {
      winners.push(order.indexOf(match.room.trickWinnerId!));
      match = resolveTrick(match);
    }
  }
  process.stdout.write(
    JSON.stringify({
      hands,
      chooser,
      trump,
      plays,
      winners,
      unitsA: match.room.handTeamA,
      unitsB: match.room.handTeamB,
      scoreA: match.room.scoreTeamA,
      scoreB: match.room.scoreTeamB,
    }) + "\n"
  );
}
