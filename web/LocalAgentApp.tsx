// The repo's local game against bots (src/local/LocalBotLabApp.tsx), with the bots driven by the
// trained network instead of the MCTS bot. Screens, engine and assets are imported from app/src/.
// Bots: network + search from the local Python server (default; falls back to the network if the
// server is not running), ?bot=rl for the network alone in the browser, ?bot=mcts for the original
// bot. A network trained with calls says words when leading (how often: per bot, in the Bot panel)
// and reads everyone's words, the player's too.
import { useEffect, useMemo, useRef, useState } from "react";
import { Toaster, toast } from "sonner";
import { BotDecision, BotSettings, DEFAULT_BOT_SETTINGS, chooseBotAction } from "../app/src/lib/bot/becaccinoBot";
import { RlModel, chooseRlBotAction, loadRlModel } from "./rlBot";
import { BotSearchSettings, PRESETS, callBias, chooseSearchBotAction, searchServerInfo } from "./searchBot";
import SearchPanel from "./SearchPanel";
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
import LocalGameScreen from "../app/src/local/LocalGameScreen";
import LocalSetupScreen from "../app/src/local/LocalSetupScreen";
import modelUrl from "./becaccino-rl.bin?url";

const LOCAL_MATCH_STORAGE_KEY = "becaccino:local-bot-match";
const LOCAL_AUTO_BOTS_STORAGE_KEY = "becaccino:local-bot-auto";
const SEARCH_SETTINGS_STORAGE_KEY = "becaccino:rl-search-settings";

type BotKind = "search" | "rl" | "mcts";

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

  const [botKind, setBotKind] = useState<BotKind>(() => {
    const requested = new URLSearchParams(window.location.search).get("bot");
    return requested === "mcts" || requested === "rl" ? requested : "search";
  });
  const [rlModel, setRlModel] = useState<RlModel | null>(null);
  const [searchReady, setSearchReady] = useState(false);
  const [serverCalls, setServerCalls] = useState(false); // the server's network says words
  const [searchSettings, setSearchSettings] = useState<Record<string, BotSearchSettings>>(() => {
    try {
      return JSON.parse(localStorage.getItem(SEARCH_SETTINGS_STORAGE_KEY) ?? "{}");
    } catch {
      return {};
    }
  });
  useEffect(() => {
    localStorage.setItem(SEARCH_SETTINGS_STORAGE_KEY, JSON.stringify(searchSettings));
  }, [searchSettings]);
  const searchBusy = useRef(false);

  useEffect(() => {
    if (botKind !== "search" || searchReady) return;
    let cancelled = false;
    searchServerInfo().then((info) => {
      if (cancelled) return;
      if (info) {
        setSearchReady(true);
        setServerCalls(info.calls);
        toast.success(`Bot: ${info.agent}`);
      } else {
        toast.error("Server di ricerca non attivo (python -m becaccino.serve): uso la rete da sola.");
        setBotKind("rl");
      }
    });
    return () => {
      cancelled = true;
    };
  }, [botKind, searchReady]);

  useEffect(() => {
    if (botKind !== "rl" || rlModel) return;
    let cancelled = false;
    loadRlModel(modelUrl)
      .then((model) => {
        if (cancelled) return;
        setRlModel(model);
        toast.success(`Bot: rete neurale (RL)${model.calls ? ", con le parole" : ""}`);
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

    if (botKind === "rl" && !rlModel) {
      return; // weights still downloading: this effect runs again once they are ready
    }
    if (botKind === "search" && !searchReady) {
      return; // server check pending: this effect runs again once it is done
    }

    const timer = window.setTimeout(() => {
      runBotStep();
    }, match.room.phase === "choose_briscola" ? 700 : 900);

    return () => window.clearTimeout(timer);
  }, [match, autoBots, botKind, rlModel, searchReady]);

  const runBotStep = async () => {
    await new Promise<void>((resolve) => {
      window.setTimeout(resolve, 0);
    });

    let decision: BotDecision | null = null;

    if (botKind === "search") {
      const snapshot = match;
      const playerId = snapshot ? getCurrentPlayerId(snapshot) : null;
      if (!snapshot || !playerId || !getPlayer(snapshot, playerId)?.isBot || searchBusy.current) return;
      if (snapshot.room.status === "ended" || !["choose_briscola", "playing"].includes(snapshot.room.phase)) return;
      searchBusy.current = true;
      try {
        decision = await chooseSearchBotAction(snapshot, playerId, searchSettings[playerId] ?? PRESETS.Normale);
      } catch (error) {
        toast.error(`${error instanceof Error ? error.message : "Server di ricerca non raggiungibile."} Uso la rete da sola.`);
        setBotKind("rl");
        return;
      } finally {
        searchBusy.current = false;
      }
      const chosen: BotDecision = decision;
      const room = snapshot.room;
      setMatch((current) => {
        // apply only if nothing moved while the server was thinking
        if (
          !current ||
          current.room.phase !== room.phase ||
          current.room.handNumber !== room.handNumber ||
          current.room.turnIndex !== room.turnIndex ||
          current.room.table.length !== room.table.length ||
          current.room.history.length !== room.history.length
        ) {
          return current;
        }
        try {
          return chosen.kind === "choose_briscola"
            ? chooseBriscola(current, playerId, chosen.action)
            : playCard(current, playerId, chosen.action, chosen.callWord);
        } catch (error) {
          toast.error(error instanceof Error ? error.message : "Errore durante il turno del bot.");
          return current;
        }
      });
      setLastBotDecision(chosen);
      return;
    }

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
            ? chooseRlBotAction(rlModel, current, player.id, callBias(searchSettings[player.id]))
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
      {match && ((botKind === "search" && searchReady) || (botKind === "rl" && rlModel)) ? (
        <SearchPanel
          bots={match.players.filter((player) => player.isBot)}
          humanTeam={match.room.teamByPlayer[match.currentUser.uid]}
          canSearch={botKind === "search"}
          calls={botKind === "search" ? serverCalls : Boolean(rlModel?.calls)}
          settings={searchSettings}
          onChange={(botId, settings) => setSearchSettings((current) => ({ ...current, [botId]: settings }))}
        />
      ) : null}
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
