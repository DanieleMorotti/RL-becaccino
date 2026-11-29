// The repo's local game against bots (src/local/LocalBotLabApp.tsx), with the bots driven by the
// trained network instead of the MCTS bot. Screens, engine and assets are imported from src/
// unchanged. Add ?bot=mcts to the URL to play against the original bot in the same UI.
import { useEffect, useMemo, useState } from "react";
import { Toaster, toast } from "sonner";
import { BotDecision, BotSettings, DEFAULT_BOT_SETTINGS, chooseBotAction } from "../../src/lib/bot/becaccinoBot";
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
} from "../../src/lib/becaccinoEngine";
import LocalGameScreen from "../../src/local/LocalGameScreen";
import LocalSetupScreen from "../../src/local/LocalSetupScreen";
import modelUrl from "./becaccino-rl.bin?url";

const LOCAL_MATCH_STORAGE_KEY = "becaccino:local-bot-match";
const LOCAL_AUTO_BOTS_STORAGE_KEY = "becaccino:local-bot-auto";

type BotKind = "rl" | "mcts";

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
  const [botSettings, setBotSettings] = useState<BotSettings>(() => {
    try {
      const raw = localStorage.getItem("becaccino:bot-settings");
      if (!raw) return DEFAULT_BOT_SETTINGS;
      return { ...DEFAULT_BOT_SETTINGS, ...JSON.parse(raw) };
    } catch {
      return DEFAULT_BOT_SETTINGS;
    }
  });

  const [botKind, setBotKind] = useState<BotKind>(() =>
    new URLSearchParams(window.location.search).get("bot") === "mcts" ? "mcts" : "rl"
  );
  const [rlModel, setRlModel] = useState<RlModel | null>(null);

  useEffect(() => {
    if (botKind !== "rl" || rlModel) return;
    let cancelled = false;
    loadRlModel(modelUrl)
      .then((model) => {
        if (cancelled) return;
        setRlModel(model);
        toast.success("Bot: rete neurale (RL)");
      })
      .catch((error) => {
        if (cancelled) return;
        toast.error(
          `${error instanceof Error ? error.message : "Modello RL non disponibile."} Uso il bot MCTS.`
        );
        setBotKind("mcts");
      });
    return () => {
      cancelled = true;
    };
  }, [botKind, rlModel]);

  const currentPlayer = useMemo(() => {
    if (!match) return null;
    const currentPlayerId = getCurrentPlayerId(match);
    return currentPlayerId ? getPlayer(match, currentPlayerId) : null;
  }, [match]);

  useEffect(() => {
    localStorage.setItem("becaccino:bot-settings", JSON.stringify(botSettings));
  }, [botSettings]);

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

    if (botKind === "rl" && !rlModel) {
      return; // weights still downloading: this effect runs again once they are ready
    }

    const timer = window.setTimeout(() => {
      runBotStep();
    }, match.room.phase === "choose_briscola" ? 700 : 900);

    return () => window.clearTimeout(timer);
  }, [match, autoBots, botKind, rlModel]);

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

      if (botKind === "rl" && !rlModel) {
        return current;
      }

      try {
        decision =
          botKind === "rl" && rlModel
            ? chooseRlBotAction(rlModel, current, player.id)
            : chooseBotAction(current, player.id, botSettings);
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
          botSettings={botSettings}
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
          onBotSettingsChange={setBotSettings}
          onResetBotSettings={() => setBotSettings(DEFAULT_BOT_SETTINGS)}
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
