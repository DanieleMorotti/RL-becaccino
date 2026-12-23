// The game against three bots. Screens, engine and card images come from app/. Each bot has a level, set
// on the start page for all of them or from the Info menu for each: Facile = the original app's MCTS bot, Normale (default) = the network, running in
// the browser, Ricerca = network + search, only while the local search server is running (searchBot.ts).
// The network says words when leading and reads everyone's words, the player's too.
import { useCallback, useEffect, useMemo, useRef, useState } from "react";
import { Toaster, toast } from "sonner";
import { BotDecision, DEFAULT_BOT_SETTINGS, chooseBotAction } from "../app/src/lib/bot/becaccinoBot";
import { chooseSearchBotAction, searchAvailable } from "./searchBot";
import { RlModel, chooseRlBotAction, loadRlModel } from "./rlBot";
import {
  BOT_IDS,
  LocalMatchSnapshot,
  chooseBriscola,
  createLocalMatch,
  getCurrentPlayerId,
  getPlayer,
  playCard,
  resolveTrick,
  startNextHand,
} from "../app/src/lib/becaccinoEngine";
import { SUITS } from "../app/src/lib/gameLogic";
import LocalGameScreen from "../app/src/local/LocalGameScreen";
import LocalSetupScreen from "../app/src/local/LocalSetupScreen";
import { BotLevel, playedLevel } from "../app/src/local/botLevels";

const PUBLISHED_WEIGHTS = "https://huggingface.co/danmor/rl-becaccino/resolve/main/becaccino_k2_int8.safetensors";
/** Locally, a network exported to web/weights.safetensors (scripts/export_web.py) is used in its place. */
const WEIGHTS_URLS = import.meta.env.DEV ? ["/weights.safetensors", PUBLISHED_WEIGHTS] : [PUBLISHED_WEIGHTS];

const LOCAL_MATCH_STORAGE_KEY = "becaccino:local-bot-match";
const LOCAL_AUTO_BOTS_STORAGE_KEY = "becaccino:local-bot-auto";
const BOT_LEVELS_STORAGE_KEY = "becaccino:bot-levels";

/** Bias on the network's "no call" logit: about 1 lead in 4 with a word instead of 2 in 5; busso
 * is still said in 4 of 5 of the hands that call for it (EXPERIMENTS K2). */
const CALL_BIAS = 2;

function isBotTurn(match: LocalMatchSnapshot) {
  const currentPlayerId = getCurrentPlayerId(match);
  const currentPlayer = currentPlayerId ? getPlayer(match, currentPlayerId) : null;
  return !!currentPlayer?.isBot;
}

function loadStoredMatch(): LocalMatchSnapshot | null {
  try {
    const raw = localStorage.getItem(LOCAL_MATCH_STORAGE_KEY);
    if (!raw) return null;
    const parsed = JSON.parse(raw) as Partial<LocalMatchSnapshot>;
    if (!parsed?.room || !parsed?.players || !parsed?.currentUser) return null;
    if (!Array.isArray(parsed.players) || !Array.isArray(parsed.room.playerOrder) || !Array.isArray(parsed.room.table)) {
      return null;
    }
    return parsed.room.status === "ended" ? null : (parsed as LocalMatchSnapshot);
  } catch {
    return null;
  }
}

function loadStoredAutoBots() {
  try {
    const raw = localStorage.getItem(LOCAL_AUTO_BOTS_STORAGE_KEY);
    return raw === null ? true : raw === "true";
  } catch {
    return true;
  }
}

/** Our score and theirs, if something would be lost by dropping the match: null before its first card. */
function progress(match: LocalMatchSnapshot | null) {
  if (!match || match.room.status === "ended") return null;
  const { handNumber, history, table, scoreTeamA, scoreTeamB } = match.room;
  return handNumber > 1 || history.length || table.length ? `${scoreTeamA}\u2013${scoreTeamB}` : null;
}

export default function LocalAgentApp() {
  const [match, setMatch] = useState<LocalMatchSnapshot | null>(() => loadStoredMatch());
  const [isPlaying, setIsPlaying] = useState(false); // false: the start page, where a saved match waits
  const [autoBots, setAutoBots] = useState(() => loadStoredAutoBots());
  const [botLevels, setBotLevels] = useState<Record<string, BotLevel>>(() => {
    try {
      return JSON.parse(localStorage.getItem(BOT_LEVELS_STORAGE_KEY) ?? "{}");
    } catch {
      return {};
    }
  });
  useEffect(() => {
    localStorage.setItem(BOT_LEVELS_STORAGE_KEY, JSON.stringify(botLevels));
  }, [botLevels]);
  const [rlModel, setRlModel] = useState<RlModel | null>(null);
  const [rlFailed, setRlFailed] = useState(false); // weights missing or unreadable: every bot plays Facile

  const loadNetwork = useCallback(() => {
    setRlFailed(false);
    loadRlModel(WEIGHTS_URLS)
      .then(setRlModel)
      .catch((error) => {
        console.warn("Weights not loaded:", error);
        setRlFailed(true);
      });
  }, []);
  useEffect(loadNetwork, [loadNetwork]);
  useEffect(() => {
    if (!rlFailed || !isPlaying) return; // the start page says it by itself
    toast.error("La rete non è disponibile: i bot giocano al livello Facile.", {
      id: "network",
      duration: 10000,
      action: { label: "Riprova", onClick: loadNetwork },
    });
    return () => {
      toast.dismiss("network"); // trying again, or back on the start page
    };
  }, [rlFailed, isPlaying, loadNetwork]);

  const [searchReady, setSearchReady] = useState(false);
  useEffect(() => {
    searchAvailable().then(setSearchReady);
  }, []);
  const availableLevels: BotLevel[] = ["facile"];
  if (rlModel || !rlFailed) availableLevels.push("normale");
  if (searchReady) availableLevels.push("ricerca");
  const levelsPlayed = new Set(BOT_IDS.map((id) => playedLevel(botLevels[id], availableLevels)));

  const currentPlayer = useMemo(() => {
    if (!match) return null;
    const currentPlayerId = getCurrentPlayerId(match);
    return currentPlayerId ? getPlayer(match, currentPlayerId) : null;
  }, [match]);

  useEffect(() => {
    if (match) {
      localStorage.setItem(LOCAL_MATCH_STORAGE_KEY, JSON.stringify(match));
    } else {
      localStorage.removeItem(LOCAL_MATCH_STORAGE_KEY);
    }
  }, [match]);

  useEffect(() => {
    localStorage.setItem(LOCAL_AUTO_BOTS_STORAGE_KEY, String(autoBots));
  }, [autoBots]);

  // Announce the briscola and who chose it once per hand (the bot screen of the app shows the suit
  // only in its Info menu and never the chooser).
  const announcedHand = useRef<string | null>(null);
  const briscolaSuit = match?.room.briscolaSuit ?? null;
  const handNumber = match?.room.handNumber ?? 0;
  useEffect(() => {
    if (!match || !briscolaSuit || !isPlaying) return;
    const key = `${handNumber}:${briscolaSuit}`;
    if (announcedHand.current === key) return;
    announcedHand.current = key;
    const suit = SUITS.find((s) => s.key === briscolaSuit)?.label ?? briscolaSuit;
    const chooserId = match.room.briscolaChooserId;
    const chooser = chooserId === match.currentUser.uid ? "te" : getPlayer(match, chooserId)?.name ?? "--";
    toast.info(`Mano ${handNumber}: briscola ${suit}, scelta da ${chooser}`, { duration: 6000 });
  }, [match, briscolaSuit, handNumber, isPlaying]);

  useEffect(() => {
    if (!match || !isPlaying || match.room.status === "ended") return;

    if (match.room.phase === "trick_end") {
      const timer = window.setTimeout(() => {
        setMatch((current) => (current ? resolveTrick(current) : current));
      }, 1300);
      return () => window.clearTimeout(timer);
    }

    if (match.room.phase === "hand_end") {
      const timer = window.setTimeout(() => {
        setMatch((current) => (current ? startNextHand(current) : current));
      }, 2500);
      return () => window.clearTimeout(timer);
    }

    if (!autoBots || !isBotTurn(match)) {
      return;
    }

    if (!rlModel && !rlFailed) {
      return; // weights still downloading: this effect runs again once they are ready
    }

    const timer = window.setTimeout(() => {
      runBotStep();
    }, match.room.phase === "choose_briscola" ? 700 : 900);

    return () => window.clearTimeout(timer);
  }, [match, isPlaying, autoBots, rlModel, rlFailed, botLevels, searchReady]);

  const runBotStep = async () => {
    await new Promise<void>((resolve) => {
      window.setTimeout(resolve, 0);
    });

    if (!match || match.room.status === "ended" || match.room.phase === "ended" || !isBotTurn(match)) return;
    const botId = getCurrentPlayerId(match)!;
    const alone = () =>
      rlModel ? chooseRlBotAction(rlModel, match, botId, CALL_BIAS) : chooseBotAction(match, botId, DEFAULT_BOT_SETTINGS);
    try {
      const level = playedLevel(botLevels[botId], availableLevels);
      let decision: BotDecision;
      if (level === "ricerca") {
        decision = await chooseSearchBotAction(match, botId, CALL_BIAS).catch(() => {
          toast.error("Il server di ricerca non risponde: i bot continuano senza.");
          setSearchReady(false);
          return alone();
        });
      } else {
        decision = level === "normale" ? alone() : chooseBotAction(match, botId, DEFAULT_BOT_SETTINGS);
      }
      const next =
        decision.kind === "choose_briscola"
          ? chooseBriscola(match, botId, decision.action)
          : playCard(match, botId, decision.action, decision.callWord);
      setMatch((current) => (current === match ? next : current)); // the game moved on meanwhile: drop it
    } catch (error) {
      toast.error(error instanceof Error ? error.message : "Errore durante il turno del bot.");
    }
  };

  const handleHumanPlayCard = (card: string, callWord?: string | null) => {
    setMatch((current) => {
      if (!current) return current;
      try {
        return playCard(current, current.currentUser.uid, card, callWord);
      } catch (error) {
        toast.error(error instanceof Error ? error.message : "Impossibile giocare la carta.");
        return current;
      }
    });
  };

  const handleHumanChooseBriscola = (suit: string) => {
    setMatch((current) => {
      if (!current) return current;
      try {
        return chooseBriscola(current, current.currentUser.uid, suit);
      } catch (error) {
        toast.error(error instanceof Error ? error.message : "Impossibile scegliere la briscola.");
        return current;
      }
    });
  };

  return (
    <>
      <Toaster position="top-center" richColors />
      {match && isPlaying ? (
        <LocalGameScreen
          match={match}
          autoBots={autoBots}
          botLevels={botLevels}
          availableLevels={availableLevels}
          currentPlayer={currentPlayer}
          savedScore={progress(match)}
          onExit={() => {
            setIsPlaying(false);
            if (match.room.status === "ended") setMatch(null);
          }}
          onNewMatch={() => {
            announcedHand.current = null;
            setMatch((current) =>
              current ? createLocalMatch(current.currentUser.displayName || "Giocatore", current.room.targetPoints) : current
            );
          }}
          onPlayCard={handleHumanPlayCard}
          onChooseBriscola={handleHumanChooseBriscola}
          onRunBotStep={runBotStep}
          onBotLevelChange={(botId, level) => setBotLevels((current) => ({ ...current, [botId]: level }))}
          onToggleAutoBots={setAutoBots}
        />
      ) : (
        <LocalSetupScreen
          savedScore={progress(match)}
          level={levelsPlayed.size === 1 ? [...levelsPlayed][0] : null}
          availableLevels={availableLevels}
          networkFailed={rlFailed}
          onLevelChange={(level) => setBotLevels(Object.fromEntries(BOT_IDS.map((id) => [id, level])))}
          onRetryNetwork={loadNetwork}
          onContinue={() => {
            announcedHand.current = null; // remind the briscola
            setIsPlaying(true);
          }}
          onStart={(playerName, targetPoints) => {
            announcedHand.current = null;
            setMatch(createLocalMatch(playerName, targetPoints));
            setIsPlaying(true);
            setAutoBots(true);
          }}
        />
      )}
    </>
  );
}
