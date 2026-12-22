// Bot driven by the policy network (self-play PPO), run directly here: no inference library is needed.
// The weights come from scripts/export_web.py.
// The observation built here must stay identical to `VecEnv.observe` in becaccino/venv.py;
// scripts/check_web_export.py verifies that both sides pick the same cards and calls.
import { LocalMatchSnapshot, TableEntry, getCurrentHandHistory, getPlayer } from "../app/src/lib/becaccinoEngine";
import { parseCard } from "../app/src/lib/gameLogic";
import type { BotDecision } from "../app/src/lib/bot/becaccinoBot";

export const SUIT_KEYS = ["CUPS", "COINS", "CLUBS", "SWORDS"];
export const RANK_KEYS = ["4", "5", "6", "7", "F", "H", "K", "1", "2", "3"]; // ascending trick strength
const RANK_UNITS = [0, 0, 0, 0, 1, 1, 1, 3, 1, 1];
const CARD_F = 26;
const GLOBAL_F = 51;
const ACTOR_DIM = 40 * CARD_F + GLOBAL_F; // observation without calls
// Calls block (after ACTOR_DIM): card led with each call [40 x 3], each relative seat has called each
// call on each suit [4 x 4 x 3], call of the current trick [3]. Only networks trained with calls read it.
export const CALL_WORDS = ["Busso", "Volo", "Striscio"]; // call ids 1, 2, 3 (0 = none)
const CALL_DIM = 40 * 3 + 4 * 4 * 3 + 3;
const OBS_DIM = ACTOR_DIM + CALL_DIM;
const LOW_RANKS = 7; // striscio talks about the cards below the ace (4 .. K)
const TOTAL_UNITS = 35;
const G0 = 40 * CARD_F;
const READ_DIM = 7 * 12 + 2 * 3 * 40;

/**
 * Read features of the other players, worked out from the observation; identical to
 * `read_features` in becaccino/features.py (checked by scripts/check_web_export.py).
 * Layout: 6 counts x 3 players x 4 suits (played, led, led high, discarded, points thrown on the
 * partner's trick, points given to the opponents), ceiling rank x 3 x 4, then per player and card
 * "excluded by a void" and "above the ceiling".
 */
export function readFeatures(obs: Float32Array): Float32Array {
  // the play so far: card and player (relative to the actor) at every step
  const card = new Int32Array(40).fill(-1);
  const rel = new Int32Array(40);
  for (let c = 0; c < 40; c += 1) {
    const base = c * CARD_F;
    let r = -1;
    for (let k = 0; k < 4; k += 1) if (obs[base + 3 + k] > 0.5) r = k;
    if (r < 0) continue;
    let trick = 0;
    let pos = 0;
    for (let i = 0; i < 10; i += 1) if (obs[base + 8 + i] > 0.5) trick = i;
    for (let i = 0; i < 4; i += 1) if (obs[base + 18 + i] > 0.5) pos = i;
    card[trick * 4 + pos] = c;
    rel[trick * 4 + pos] = r;
  }

  const counts = new Float32Array(6 * 12); // [feature][player 1..3][suit]
  const ceil = new Float32Array(12).fill(9);
  for (let trick = 0; trick < 10; trick += 1) {
    const lead = card[trick * 4];
    if (lead < 0) break;
    const leadSuit = Math.floor(lead / 10);
    let bestStrength = -1;
    let bestPos = 0;
    for (let p = 0; p < 4; p += 1) {
      const step = trick * 4 + p;
      const c = card[step];
      if (c < 0) break;
      const suit = Math.floor(c / 10);
      const rank = c % 10;
      const strength = suit === 0 ? 20 + rank : suit === leadSuit ? 10 + rank : 0;
      const r = rel[step];
      if (r > 0) {
        const at = (f: number) => f * 12 + (r - 1) * 4 + suit;
        const later = p >= 1;
        const beat = strength > (later ? bestStrength : -1);
        const bestCard = card[trick * 4 + bestPos];
        const partnerWins = later && (((rel[trick * 4 + bestPos] - r) % 2) + 2) % 2 === 0;
        const opponentsWin = later && !partnerWins;
        const followed = suit === leadSuit;
        counts[at(0)] += 1;
        if (p === 0) counts[at(1)] += 1;
        if (p === 0 && rank >= 7) counts[at(2)] += 1;
        if (!followed && suit !== 0) counts[at(3)] += 1;
        if (partnerWins && !beat) counts[at(4)] += RANK_UNITS[rank];
        if (opponentsWin && !beat) counts[at(5)] += RANK_UNITS[rank];
        if (later && followed && !beat && opponentsWin && Math.floor(bestCard / 10) === leadSuit) {
          ceil[(r - 1) * 4 + suit] = Math.min(ceil[(r - 1) * 4 + suit], bestCard % 10);
        }
      }
      if (strength > bestStrength) {
        bestStrength = strength;
        bestPos = p;
      }
    }
  }

  const out = new Float32Array(READ_DIM);
  for (let f = 0; f < 6; f += 1) {
    for (let i = 0; i < 12; i += 1) out[f * 12 + i] = counts[f * 12 + i] / (f < 4 ? 10 : 9);
  }
  for (let i = 0; i < 12; i += 1) out[72 + i] = ceil[i] / 9;
  for (let k = 0; k < 3; k += 1) {
    for (let c = 0; c < 40; c += 1) {
      if (obs[c * CARD_F + 2] <= 0.5) continue; // only hidden cards
      const suit = Math.floor(c / 10);
      if (obs[G0 + 22 + k * 4 + suit] > 0.5) out[84 + k * 40 + c] = 1;
      if (c % 10 > ceil[k * 4 + suit]) out[204 + k * 40 + c] = 1;
    }
  }
  return out;
}

/** A tensor in the header of a .safetensors file; offsets in bytes from the end of the header. */
interface TensorInfo {
  dtype: string;
  shape: number[];
  data_offsets: [number, number];
}

function halfToFloat(h: number) {
  const sign = h & 0x8000 ? -1 : 1;
  const exp = (h >> 10) & 0x1f;
  const frac = h & 0x3ff;
  if (exp === 0) return sign * frac * 2 ** -24;
  if (exp === 31) return frac ? NaN : sign * Infinity;
  return sign * (1 + frac / 1024) * 2 ** (exp - 15);
}

function erf(x: number) {
  const sign = x < 0 ? -1 : 1;
  const a = Math.abs(x);
  const t = 1 / (1 + 0.3275911 * a);
  const poly = ((((1.061405429 * t - 1.453152027) * t + 1.421413741) * t - 0.284496736) * t + 0.254829592) * t;
  return sign * (1 - poly * Math.exp(-a * a));
}

function gelu(v: Float32Array) {
  const out = new Float32Array(v.length);
  for (let i = 0; i < v.length; i += 1) {
    out[i] = 0.5 * v[i] * (1 + erf(v[i] * Math.SQRT1_2));
  }
  return out;
}

export class RlModel {
  private tensors = new Map<string, Float32Array>();
  private blocks: number;
  private width: number;
  private read: boolean; // the network also takes the read features
  readonly calls: boolean; // the network reads the calls and has a call head

  /** `buffer`: a .safetensors file written by scripts/export_web.py (its layout is described there). */
  constructor(buffer: ArrayBuffer) {
    const view = new DataView(buffer);
    // the file starts with the header's length (uint64; the high half is 0) and the header, in JSON
    const dataStart = buffer.byteLength > 8 ? 8 + view.getUint32(0, true) : Infinity;
    if (dataStart > buffer.byteLength) throw new Error("File del modello RL non valido.");
    const { __metadata__: metadata, ...tensors } = JSON.parse(
      new TextDecoder().decode(new Uint8Array(buffer, 8, dataStart - 8))
    ) as { __metadata__: { config: string } } & Record<string, TensorInfo>;
    const config = JSON.parse(metadata.config);
    this.blocks = config.blocks;
    this.width = config.width;
    this.read = Boolean(config.read);
    this.calls = Boolean(config.calls);

    const float16 = (name: string) => {
      const [start, end] = tensors[name].data_offsets;
      return Float32Array.from({ length: (end - start) / 2 }, (_, i) =>
        halfToFloat(view.getUint16(dataStart + start + 2 * i, true))
      );
    };
    for (const [name, { dtype, shape, data_offsets: [start, end] }] of Object.entries(tensors)) {
      if (name.endsWith(".scale")) continue;
      if (dtype === "F16") {
        this.tensors.set(name, float16(name));
        continue;
      }
      const q = new Int8Array(buffer, dataStart + start, end - start);
      const scale = float16(`${name}.scale`);
      const [rows, cols] = shape;
      const values = new Float32Array(q.length);
      for (let r = 0; r < rows; r += 1) {
        for (let c = 0; c < cols; c += 1) values[r * cols + c] = q[r * cols + c] * scale[r];
      }
      this.tensors.set(name, values);
    }
  }

  private get(name: string) {
    const tensor = this.tensors.get(name);
    if (!tensor) throw new Error(`Tensore mancante nel modello RL: ${name}`);
    return tensor;
  }

  private linear(name: string, input: Float32Array) {
    const weight = this.get(`${name}.weight`);
    const bias = this.get(`${name}.bias`);
    const inDim = input.length;
    const out = new Float32Array(bias.length);
    for (let o = 0; o < out.length; o += 1) {
      let sum = bias[o];
      const row = o * inDim;
      for (let i = 0; i < inDim; i += 1) {
        sum += weight[row + i] * input[i];
      }
      out[o] = sum;
    }
    return out;
  }

  /** First layer: the observation is mostly zeros, so only the non-zero inputs are visited. */
  private sparseLinear(name: string, input: Float32Array) {
    const weight = this.get(`${name}.weight`);
    const bias = this.get(`${name}.bias`);
    const inDim = input.length;
    const active: number[] = [];
    for (let i = 0; i < inDim; i += 1) {
      if (input[i] !== 0) active.push(i);
    }
    const out = new Float32Array(bias.length);
    for (let o = 0; o < out.length; o += 1) {
      let sum = bias[o];
      const row = o * inDim;
      for (const i of active) {
        sum += weight[row + i] * input[i];
      }
      out[o] = sum;
    }
    return out;
  }

  private layerNorm(name: string, input: Float32Array) {
    const weight = this.get(`${name}.weight`);
    const bias = this.get(`${name}.bias`);
    const n = input.length;
    let mean = 0;
    for (let i = 0; i < n; i += 1) mean += input[i];
    mean /= n;
    let variance = 0;
    for (let i = 0; i < n; i += 1) variance += (input[i] - mean) ** 2;
    const scale = 1 / Math.sqrt(variance / n + 1e-5);
    const out = new Float32Array(n);
    for (let i = 0; i < n; i += 1) {
      out[i] = (input[i] - mean) * scale * weight[i] + bias[i];
    }
    return out;
  }

  /** Last hidden layer for a full observation (OBS_DIM); networks without calls read only its first ACTOR_DIM. */
  hidden(obs: Float32Array) {
    const dim = this.calls ? OBS_DIM : ACTOR_DIM;
    let input = obs.subarray(0, dim);
    if (this.read) {
      input = new Float32Array(dim + READ_DIM);
      input.set(obs.subarray(0, dim));
      input.set(readFeatures(obs), dim);
    }
    let x = gelu(this.sparseLinear("trunk.inp", input));
    for (let b = 0; b < this.blocks; b += 1) {
      const prefix = `trunk.blocks.${b}`;
      const hidden = gelu(this.linear(`${prefix}.fc1`, this.layerNorm(`${prefix}.norm`, x)));
      const delta = this.linear(`${prefix}.fc2`, hidden);
      for (let i = 0; i < this.width; i += 1) delta[i] += x[i];
      x = delta;
    }
    return gelu(this.layerNorm("trunk.norm", x));
  }

  cardLogits(h: Float32Array) {
    return this.linear("card_head", h);
  }

  /** Logits of busso, volo, striscio against no call (0) for leading with `card`. */
  callLogits(h: Float32Array, card: number) {
    const weight = this.get("call_head.weight");
    const bias = this.get("call_head.bias");
    const out = [0, 0, 0];
    for (let k = 0; k < 3; k += 1) {
      const o = card * 3 + k;
      let sum = bias[o];
      for (let i = 0; i < h.length; i += 1) sum += weight[o * h.length + i] * h[i];
      out[k] = sum;
    }
    return out;
  }

  trumpScore(obs: Float32Array) {
    return this.linear("trump_head", this.hidden(obs))[0];
  }
}

const HUB = "https://huggingface.co/";

/** The weights file. A published file is kept in the browser's cache for later visits: a new network
 * gets a new file name, so the copy is never out of date. */
async function fetchWeights(url: string): Promise<ArrayBuffer> {
  const cache = url.startsWith("https://") ? await caches.open("becaccino-weights").catch(() => null) : null;
  const saved = await cache?.match(url);
  if (saved) return saved.arrayBuffer();
  const response = await fetch(url);
  if (!response.ok) throw new Error(`Modello RL non trovato (${response.status}).`);
  await cache?.put(url, response.clone()).catch(() => {}); // no room: just not kept
  if (url.startsWith(HUB)) {
    // Hugging Face counts the downloads of a model by the requests for its config.json (becaccino/paths.py)
    fetch(url.replace(/[^/]+$/, "config.json"), { method: "HEAD" }).catch(() => {});
  }
  return response.arrayBuffer();
}

let modelPromise: Promise<RlModel> | null = null;

/** The network from the first of `urls` that has it, loaded once (about 2.3 MB) and kept in memory. */
export function loadRlModel(urls: string[]): Promise<RlModel> {
  modelPromise ??= (async () => {
    let failure: unknown;
    for (const url of urls) {
      try {
        return new RlModel(await fetchWeights(url));
      } catch (error) {
        failure = error;
      }
    }
    modelPromise = null; // a later call tries again
    throw failure;
  })();
  return modelPromise;
}

/** Card id in the frame where the briscola is suit 0 (suit * 10 + rank strength). */
function canonicalId(card: string, trump: number) {
  const { suit, rank } = parseCard(card);
  return ((SUIT_KEYS.indexOf(suit) - trump + 4) % 4) * 10 + RANK_KEYS.indexOf(rank);
}

function cardFromCanonical(id: number, trump: number) {
  return `${SUIT_KEYS[(Math.floor(id / 10) + trump) % 4]}-${RANK_KEYS[id % 10]}`;
}

function beats(card: number, best: number) {
  const suit = Math.floor(card / 10);
  const bestSuit = Math.floor(best / 10);
  return (suit === bestSuit && card % 10 > best % 10) || (suit === 0 && bestSuit !== 0);
}

interface Encoded {
  obs: Float32Array;
  legal: number[];
  inHand: Uint8Array;
}

/**
 * What `playerId` knows, as the network expects it. Seats are relative to the player
 * (0 = me, 1 = next to play, 2 = partner, 3 = previous); `trump` is the briscola suit index,
 * or the candidate suit while the briscola is being chosen (`trumpPhase`).
 */
function encodeObservation(match: LocalMatchSnapshot, playerId: string, trump: number, trumpPhase: boolean): Encoded {
  const room = match.room;
  const order = room.playerOrder;
  const me = order.indexOf(playerId);
  const rel = (id: string) => (me - order.indexOf(id) + 4) % 4; // the engine walks playerOrder backwards
  const player = getPlayer(match, playerId);
  if (!player) throw new Error("Bot non trovato.");

  const tricks = trumpPhase ? [] : getCurrentHandHistory(match);
  const table: TableEntry[] = trumpPhase ? [] : room.table;
  const t = tricks.length * 4 + table.length;

  const playedStep = new Int32Array(40).fill(-1);
  const playedRel = new Int32Array(40);
  const won = new Uint8Array(40);
  const voids = [0, 1, 2, 3].map(() => [false, false, false, false]);
  const obs = new Float32Array(OBS_DIM);
  const callOf = (entry: TableEntry) => CALL_WORDS.indexOf(entry.callWord ?? "") + 1; // 0 = none
  const readEntries = (entries: TableEntry[], firstStep: number) => {
    const leadSuit = entries.length ? Math.floor(canonicalId(entries[0].card, trump) / 10) : -1;
    entries.forEach((entry, index) => {
      const id = canonicalId(entry.card, trump);
      playedStep[id] = firstStep + index;
      playedRel[id] = rel(entry.playerId);
      if (index > 0 && Math.floor(id / 10) !== leadSuit) {
        voids[rel(entry.playerId)][leadSuit] = true;
      }
      const call = index === 0 ? callOf(entry) : 0;
      if (call > 0) {
        obs[ACTOR_DIM + id * 3 + call - 1] = 1;
        obs[ACTOR_DIM + 120 + rel(entry.playerId) * 12 + leadSuit * 3 + call - 1] = 1;
      }
    });
  };
  tricks.forEach((trick, index) => {
    readEntries(trick.entries, index * 4);
    const winning = trick.entries.find((entry) => entry.playerId === trick.winnerId);
    if (winning) won[canonicalId(winning.card, trump)] = 1;
  });
  readEntries(table, tricks.length * 4);
  const currentCall = table.length ? callOf(table[0]) : 0;
  if (currentCall > 0) obs[ACTOR_DIM + 168 + currentCall - 1] = 1;

  const inHand = new Uint8Array(40);
  for (const card of player.hand) inHand[canonicalId(card, trump)] = 1;

  const leadSuit = table.length ? Math.floor(canonicalId(table[0].card, trump) / 10) : -1;
  let bestCard = -1;
  let bestRel = -1;
  let tableUnits = 0;
  for (const entry of table) {
    const id = canonicalId(entry.card, trump);
    tableUnits += RANK_UNITS[id % 10];
    if (bestCard < 0 || beats(id, bestCard)) {
      bestCard = id;
      bestRel = rel(entry.playerId);
    }
  }

  let canFollow = false;
  for (let c = 0; c < 40; c += 1) {
    if (inHand[c] && Math.floor(c / 10) === leadSuit) canFollow = true;
  }
  const legal: number[] = [];
  const unseenPerSuit = [0, 0, 0, 0];
  const minePerSuit = [0, 0, 0, 0];
  const unseen = new Uint8Array(40);
  for (let c = 0; c < 40; c += 1) {
    const suit = Math.floor(c / 10);
    if (inHand[c]) {
      minePerSuit[suit] += 1;
      if (!canFollow || suit === leadSuit) legal.push(c);
    } else if (playedStep[c] < 0) {
      unseen[c] = 1;
      unseenPerSuit[suit] += 1;
    }
  }

  const firstTableStep = 4 * Math.floor(t / 4);
  for (let suit = 0; suit < 4; suit += 1) {
    let higherUnseen = 0;
    for (let rank = 9; rank >= 0; rank -= 1) {
      const c = suit * 10 + rank;
      const base = c * CARD_F;
      const step = playedStep[c];
      obs[base] = inHand[c];
      obs[base + 1] = inHand[c] && (!canFollow || suit === leadSuit) ? 1 : 0;
      obs[base + 2] = unseen[c];
      if (step >= 0) {
        obs[base + 3 + playedRel[c]] = 1;
        obs[base + 7] = step >= firstTableStep ? 1 : 0;
        obs[base + 8 + Math.floor(step / 4)] = 1;
        obs[base + 18 + (step % 4)] = 1;
      }
      obs[base + 22] = won[c];
      obs[base + 23] = suit === leadSuit ? 1 : 0;
      obs[base + 24] = c === bestCard ? 1 : 0;
      obs[base + 25] = higherUnseen / 9;
      higherUnseen += unseen[c];
    }
  }

  const g = 40 * CARD_F;
  if (leadSuit >= 0) obs[g + leadSuit] = 1;
  obs[g + 4 + (t % 4)] = 1;
  obs[g + 8 + Math.min(Math.floor(t / 4), 9)] = 1;
  obs[g + 18 + rel(room.briscolaChooserId)] = 1;
  for (let seat = 1; seat < 4; seat += 1) {
    for (let suit = 0; suit < 4; suit += 1) {
      obs[g + 22 + (seat - 1) * 4 + suit] = voids[seat][suit] ? 1 : 0;
    }
  }
  const teamA = room.teamByPlayer[playerId] === "A";
  const myUnits = trumpPhase ? 0 : teamA ? room.handTeamA : room.handTeamB;
  const oppUnits = trumpPhase ? 0 : teamA ? room.handTeamB : room.handTeamA;
  obs[g + 34] = myUnits / TOTAL_UNITS;
  obs[g + 35] = oppUnits / TOTAL_UNITS;
  obs[g + 36] = tableUnits / 9;
  if (bestRel >= 0) obs[g + 37 + bestRel] = 1;
  for (let suit = 0; suit < 4; suit += 1) {
    obs[g + 41 + suit] = unseenPerSuit[suit] / 10;
    obs[g + 45 + suit] = minePerSuit[suit] / 10;
  }
  obs[g + 49] = bestRel === 2 ? 1 : 0;
  obs[g + 50] = trumpPhase ? 1 : 0;
  return { obs, legal, inHand };
}

/** Calls allowed when leading with `card` (canonical id), as `VecEnv.call_mask` with truthful calls:
 * busso always, volo if it is the last card of its suit in hand, striscio if another card of that
 * suit below the ace is left. */
function callMask(inHand: Uint8Array, card: number) {
  const suit = Math.floor(card / 10);
  let others = 0;
  let low = 0;
  for (let c = suit * 10; c < suit * 10 + 10; c += 1) {
    if (!inHand[c] || c === card) continue;
    others += 1;
    if (c % 10 < LOW_RANKS) low += 1;
  }
  return [true, true, others === 0, low > 0];
}

/**
 * The network's call for leading with `card`: the most likely allowed call, after adding `callBias`
 * to "no call" (0: as trained, about two leads in three; higher: fewer calls). Returns the word or null.
 */
function chooseCall(model: RlModel, h: Float32Array, inHand: Uint8Array, card: number, callBias: number) {
  const mask = callMask(inHand, card);
  const logits = [callBias, ...model.callLogits(h, card)];
  let best = 0;
  for (let k = 1; k < 4; k += 1) if (mask[k] && logits[k] > logits[best]) best = k;
  return best ? CALL_WORDS[best - 1] : null;
}

/** `callBias`: added to the "no call" logit when the bot leads (0: as trained; higher: fewer calls). */
export function chooseRlBotAction(
  model: RlModel,
  match: LocalMatchSnapshot,
  playerId: string,
  callBias = 0
): BotDecision {
  const room = match.room;
  const player = getPlayer(match, playerId);
  if (!player) {
    throw new Error("Bot non trovato.");
  }

  if (room.phase === "choose_briscola") {
    const scores = SUIT_KEYS.map((_, suit) => model.trumpScore(encodeObservation(match, playerId, suit, true).obs));
    const best = scores.indexOf(Math.max(...scores));
    return {
      kind: "choose_briscola",
      action: SUIT_KEYS[best],
      summary: `${player.name} sceglie ${SUIT_KEYS[best]} come briscola (rete RL).`,
      candidates: [],
      callWord: null,
    };
  }

  if (room.phase !== "playing" || !room.briscolaSuit) {
    throw new Error("Il bot puo' decidere solo durante la scelta della briscola o la fase di gioco.");
  }

  const trump = SUIT_KEYS.indexOf(room.briscolaSuit);
  const { obs, legal, inHand } = encodeObservation(match, playerId, trump, false);
  if (!legal.length) {
    throw new Error("Nessuna carta giocabile per il bot.");
  }
  const h = model.hidden(obs);
  const logits = model.cardLogits(h);
  const top = Math.max(...legal.map((c) => logits[c]));
  const weights = legal.map((c) => Math.exp(logits[c] - top));
  const total = weights.reduce((sum, w) => sum + w, 0);
  const candidates = legal
    .map((c, index) => ({
      action: cardFromCanonical(c, trump),
      visits: 0,
      value: logits[c],
      prior: weights[index] / total,
    }))
    .sort((a, b) => b.value - a.value);
  const chosen = legal.reduce((best, c) => (logits[c] > logits[best] ? c : best), legal[0]);
  const callWord = model.calls && !room.table.length ? chooseCall(model, h, inHand, chosen, callBias) : null;
  return {
    kind: "play_card",
    action: candidates[0].action,
    summary:
      `${player.name} gioca ${candidates[0].action}${callWord ? ` (${callWord})` : ""}` +
      ` (rete RL, ${(candidates[0].prior * 100).toFixed(0)}%).`,
    candidates: candidates.slice(0, 5),
    callWord,
  };
}
