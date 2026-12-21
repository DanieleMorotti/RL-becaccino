// The repo's local game against bots (src/local/LocalBotLabApp.tsx), with the trained network as a
// bot. Screens, engine and assets are imported from app/src/. Each bot has a level, set from the Info
// menu: Facile = the app's MCTS bot, Normale (default) = the network, running in the browser. A
// network trained with calls says words when leading and reads everyone's words, the player's too.
import { useEffect, useMemo, useRef, useState } from "react";
import { Toaster, toast } from "sonner";
import { BotDecision, DEFAULT_BOT_SETTINGS, chooseBotAction } from "../app/src/lib/bot/becaccinoBot";
import { RlModel, chooseRlBotAction, loadRlModel } from "./rlBot";
import {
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
import LocalGameScreen, { BotLevel } from "../app/src/local/LocalGameScreen";
import LocalSetupScreen from "../app/src/local/LocalSetupScreen";
import modelUrl from "./becaccino-rl.bin?url";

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
    return parsed as LocalMatchSnapshot;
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

function clearStoredLocalState() {
  localStorage.removeItem(LOCAL_MATCH_STORAGE_KEY);
  localStorage.removeItem(LOCAL_AUTO_BOTS_STORAGE_KEY);
}

export default function LocalBotLabApp() {
  const [match, setMatch] = useState<LocalMatchSnapshot | null>(() => loadStoredMatch());
  const [autoBots, setAutoBots] = useState(() => loadStoredAutoBots());
  const [lastBotDecision, setLastBotDecision] = useState<BotDecision | null>(null);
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

  useEffect(() => {
    let cancelled = false;
    loadRlModel(modelUrl)
      .then((model) => {
        if (!cancelled) setRlModel(model);
      })
      .catch((error) => {
        if (cancelled) return;
        toast.error(`${error instanceof Error ? error.message : "Rete neurale non disponibile."} Tutti i bot giocano Facile.`);
        setRlFailed(true);
      });
    return () => {
      cancelled = true;
    };
  }, []);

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
    if (!match || !briscolaSuit) return;
    const key = `${handNumber}:${briscolaSuit}`;
    if (announcedHand.current === key) return;
    announcedHand.current = key;
    const suit = SUITS.find((s) => s.key === briscolaSuit)?.label ?? briscolaSuit;
    const chooserId = match.room.briscolaChooserId;
    const chooser = chooserId === match.currentUser.uid ? "te" : getPlayer(match, chooserId)?.name ?? "--";
    toast.info(`Mano ${handNumber}: briscola ${suit}, scelta da ${chooser}`, { duration: 6000 });
  }, [match, briscolaSuit, handNumber]);

  useEffect(() => {
    if (!match) return;

    if (match.room.status === "ended" || match.room.phase === "ended") {
      const timer = window.setTimeout(() => {
        clearStoredLocalState();
        setMatch(null);
        setLastBotDecision(null);
      }, 4500);
      return () => window.clearTimeout(timer);
    }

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
  }, [match, autoBots, rlModel, rlFailed, botLevels]);

  const runBotStep = async () => {
    await new Promise<void>((resolve) => {
      window.setTimeout(resolve, 0);
    });

    let decision: BotDecision | null = null;

    setMatch((current) => {
      if (!current) return current;
      if (current.room.status === "ended" || current.room.phase === "ended") {
        return current;
      }
      const currentPlayerId = getCurrentPlayerId(current);
      const player = currentPlayerId ? getPlayer(current, currentPlayerId) : null;
      if (!player?.isBot) {
        return current;
      }

      try {
        decision =
          rlModel && (botLevels[player.id] ?? "normale") === "normale"
            ? chooseRlBotAction(rlModel, current, player.id, CALL_BIAS)
            : chooseBotAction(current, player.id, DEFAULT_BOT_SETTINGS);
        if (decision.kind === "choose_briscola") {
          return chooseBriscola(current, player.id, decision.action);
        }
        return playCard(current, player.id, decision.action, decision.callWord);
      } catch (error) {
        toast.error(error instanceof Error ? error.message : "Errore durante il turno del bot.");
        return current;
      }
    });

    if (decision) {
      setLastBotDecision(decision);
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
      {match ? (
        <LocalGameScreen
          match={match}
          autoBots={autoBots}
          botLevels={botLevels}
          networkAvailable={!rlFailed}
          currentPlayer={currentPlayer}
          lastBotDecision={lastBotDecision}
          onExit={() => {
            clearStoredLocalState();
            setMatch(null);
            setLastBotDecision(null);
          }}
          onNewMatch={() => {
            setMatch((current) =>
              current ? createLocalMatch(current.currentUser.displayName || "Tester", current.room.targetPoints) : current
            );
            setLastBotDecision(null);
          }}
          onPlayCard={handleHumanPlayCard}
          onChooseBriscola={handleHumanChooseBriscola}
          onRunBotStep={runBotStep}
          onBotLevelChange={(botId, level) => setBotLevels((current) => ({ ...current, [botId]: level }))}
          onToggleAutoBots={setAutoBots}
        />
      ) : (
        <LocalSetupScreen
          onStart={(playerName, targetPoints) => {
            setMatch(createLocalMatch(playerName, targetPoints));
            setLastBotDecision(null);
            setAutoBots(true);
          }}
        />
      )}
    </>
  );
}
