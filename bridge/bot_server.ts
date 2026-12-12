// Exposes the web app's bots over stdin/stdout JSON lines, so the Python arena can play against
// the *real* TypeScript code: the PUCT bot (default) or the exported network (`bot: "rl"`).
//   node_modules/.bin/tsx bridge/bot_server.ts
import * as fs from "node:fs";
import * as readline from "node:readline";
import { LocalMatchSnapshot, LocalPlayer, Team } from "../app/src/lib/becaccinoEngine";
import { DEFAULT_BOT_SETTINGS, chooseBotAction } from "../app/src/lib/bot/becaccinoBot";
import { RlModel, chooseRlBotAction } from "../web/rlBot";

interface Entry {
  seat: number;
  card: string;
  callWord?: string | null;
}

interface Request {
  id: number;
  seat: number; // index in playerOrder of the bot that has to act
  hands: string[][];
  trump: string | null;
  chooser: number;
  table: Entry[];
  history: { entries: Entry[]; winner: number }[];
  unitsA: number;
  unitsB: number;
  settings?: Record<string, number>;
  bot?: "mcts" | "rl";
  callBias?: number; // exported network: added to its "no call" logit
}

let rlModel: RlModel | null = null;
function getRlModel() {
  if (!rlModel) {
    const file = fs.readFileSync(process.env.RL_WEB_BIN ?? "web/becaccino-rl.bin"); // RL_WEB_BIN: test another export
    rlModel = new RlModel(file.buffer.slice(file.byteOffset, file.byteOffset + file.byteLength) as ArrayBuffer);
  }
  return rlModel;
}

const ids = ["p0", "p1", "p2", "p3"];
const teamOf = (i: number): Team => (i % 2 === 0 ? "A" : "B");

function toEntry(entry: Entry) {
  const out: { playerId: string; card: string; callWord?: string } = {
    playerId: ids[entry.seat],
    card: entry.card,
  };
  if (entry.callWord) out.callWord = entry.callWord;
  return out;
}

function buildMatch(req: Request): LocalMatchSnapshot {
  const players: LocalPlayer[] = ids.map((id, i) => ({
    id,
    name: id,
    team: teamOf(i),
    hand: [...req.hands[i]],
    isBot: true,
  }));
  return {
    currentUser: { uid: "p0", displayName: "p0" },
    players,
    room: {
      id: "BRIDGE",
      hostId: "p0",
      status: "playing",
      phase: req.trump ? "playing" : "choose_briscola",
      targetPoints: 31,
      handNumber: 1,
      playerOrder: [...ids],
      teamByPlayer: { p0: "A", p1: "B", p2: "A", p3: "B" },
      table: req.table.map(toEntry),
      history: req.history.map((trick, index) => ({
        handNumber: 1,
        trickNumber: index + 1,
        briscolaSuit: req.trump ?? "",
        winnerId: ids[trick.winner],
        points: 0,
        entries: trick.entries.map(toEntry),
      })),
      events: [],
      briscolaSuit: req.trump,
      briscolaChooserId: ids[req.chooser],
      briscolaChooserIndex: req.chooser,
      turnIndex: req.seat,
      trickWinnerId: null,
      trickCount: req.history.length,
      scoreTeamA: 0,
      scoreTeamB: 0,
      handTeamA: req.unitsA,
      handTeamB: req.unitsB,
    },
  };
}

const rl = readline.createInterface({ input: process.stdin });
rl.on("line", (line) => {
  if (!line.trim()) return;
  const req = JSON.parse(line) as Request;
  try {
    const settings = { ...DEFAULT_BOT_SETTINGS, ...(req.settings ?? {}) };
    const decision =
      req.bot === "rl"
        ? chooseRlBotAction(getRlModel(), buildMatch(req), ids[req.seat], req.callBias ?? 0)
        : chooseBotAction(buildMatch(req), ids[req.seat], settings);
    process.stdout.write(
      JSON.stringify({ id: req.id, action: decision.action, callWord: decision.callWord ?? null }) + "\n"
    );
  } catch (error) {
    process.stdout.write(JSON.stringify({ id: req.id, error: String(error) }) + "\n");
  }
});
