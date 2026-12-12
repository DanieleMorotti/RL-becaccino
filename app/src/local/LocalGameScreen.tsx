import { useEffect, useMemo, useRef, useState } from "react";
import {
  Bot,
  BrainCircuit,
  ChevronDown,
  ChevronUp,
  Eye,
  EyeOff,
  Loader2,
  LogOut,
  Play,
  RotateCcw,
  Settings2,
  X,
} from "lucide-react";
import { BotDecision, BotSettings } from "../lib/bot/becaccinoBot";
import {
  LocalMatchSnapshot,
  LocalPlayer,
  getCurrentPlayerId,
  getPlayer,
  getVisibleHands,
  getWinningEntry,
} from "../lib/becaccinoEngine";
import {
  SUITS,
  TRICK_RANK,
  cardImage,
  formatCard,
  parseCard,
  pointsFromUnits,
} from "../lib/gameLogic";
import { cn } from "../lib/utils";

const CALL_WORDS = ["Busso", "Volo", "Striscio"];

interface LocalGameScreenProps {
  match: LocalMatchSnapshot;
  autoBots: boolean;
  botSettings: BotSettings;
  currentPlayer: LocalPlayer | null;
  lastBotDecision: BotDecision | null;
  onExit: () => void;
  onNewMatch: () => void;
  onPlayCard: (card: string, callWord?: string | null) => void;
  onChooseBriscola: (suit: string) => void;
  onBotSettingsChange: (settings: BotSettings) => void;
  onResetBotSettings: () => void;
  onRunBotStep: () => void | Promise<void>;
  onToggleAutoBots: (value: boolean) => void;
}

export default function LocalGameScreen({
  match,
  autoBots,
  botSettings,
  currentPlayer,
  lastBotDecision,
  onExit,
  onNewMatch,
  onPlayCard,
  onChooseBriscola,
  onBotSettingsChange,
  onResetBotSettings,
  onRunBotStep,
  onToggleAutoBots,
}: LocalGameScreenProps) {
  const [isHandOpen, setIsHandOpen] = useState(window.innerWidth >= 900);
  const [selectedCardToPlay, setSelectedCardToPlay] = useState<string | null>(null);
  const [selectedCallWord, setSelectedCallWord] = useState<string | null>(null);
  const [isCallMenuOpen, setIsCallMenuOpen] = useState(false);
  const [showDebugPanel, setShowDebugPanel] = useState(false);
  const [showSettingsPanel, setShowSettingsPanel] = useState(false);
  const [isScoresOpen, setIsScoresOpen] = useState(false);
  const [isInfoOpen, setIsInfoOpen] = useState(false);
  const [manualBotStepPending, setManualBotStepPending] = useState(false);
  const manualBotStepLockRef = useRef(false);

  const me = getPlayer(match, match.currentUser.uid);
  const room = match.room;
  const order = room.playerOrder;
  const phase = room.phase;
  const turnPlayerId = getCurrentPlayerId(match);
  const isMyTurn = turnPlayerId === match.currentUser.uid;
  const isLead = room.table.length === 0;
  const canCall = isMyTurn && phase === "playing" && !!room.briscolaSuit && isLead;
  const leadSuit = room.table.length ? parseCard(room.table[0].card).suit : null;
  const hasLeadSuit = me?.hand.some((card) => parseCard(card).suit === leadSuit);
  const tableBgUrl = `${import.meta.env.BASE_URL}assets/table.jpg`;

  useEffect(() => {
    const handleResize = () => {
      setIsHandOpen(window.innerWidth >= 900);
      if (window.innerWidth < 900) {
        setShowDebugPanel(false);
      }
    };
    window.addEventListener("resize", handleResize);
    return () => window.removeEventListener("resize", handleResize);
  }, []);

  useEffect(() => {
    if (!canCall) {
      setSelectedCallWord(null);
      setIsCallMenuOpen(false);
    }
  }, [canCall]);

  useEffect(() => {
    manualBotStepLockRef.current = false;
    setManualBotStepPending(false);
  }, [turnPlayerId, autoBots, phase, room.table.length]);

  useEffect(() => {
    const handleClickOutside = (event: MouseEvent) => {
      const target = event.target as HTMLElement;
      if (document.contains(target) && !target.closest(".hud-menu")) {
        setIsScoresOpen(false);
        setIsInfoOpen(false);
      }
    };
    document.addEventListener("click", handleClickOutside);
    return () => document.removeEventListener("click", handleClickOutside);
  }, []);

  const seatMap = useMemo(() => {
    const startIndex = order.indexOf(match.currentUser.uid);
    return {
      bottom: order[startIndex],
      left: order[(startIndex + 1) % order.length],
      top: order[(startIndex + 2) % order.length],
      right: order[(startIndex + 3) % order.length],
    };
  }, [order, match.currentUser.uid]);

  const sortedHand = useMemo(() => {
    return [...(me?.hand ?? [])].sort((left, right) => {
      const a = parseCard(left);
      const b = parseCard(right);
      if (a.suit !== b.suit) return a.suit.localeCompare(b.suit);
      return (TRICK_RANK.get(b.rank) ?? 99) - (TRICK_RANK.get(a.rank) ?? 99);
    });
  }, [me?.hand]);

  const visibleHands = getVisibleHands(match);

  const isCardPlayable = (card: string) => {
    if (phase !== "playing" || !isMyTurn || !room.briscolaSuit) return false;
    if (leadSuit && hasLeadSuit) {
      return parseCard(card).suit === leadSuit;
    }
    return true;
  };

  const handleCardClick = (card: string) => {
    if (!isCardPlayable(card)) return;
    if (selectedCardToPlay === card) {
      onPlayCard(card, selectedCallWord);
      setSelectedCardToPlay(null);
      setSelectedCallWord(null);
      return;
    }
    setSelectedCardToPlay(card);
  };

  const currentWinningPlayerId = room.briscolaSuit
    ? getWinningEntry(room.table, room.briscolaSuit)?.playerId ?? null
    : null;
  const isOverlayOpen = showDebugPanel || showSettingsPanel;

  const toggleHandsModal = () => {
    setShowSettingsPanel(false);
    setIsInfoOpen(false);
    setIsScoresOpen(false);
    setShowDebugPanel((value) => !value);
  };

  const toggleSettingsModal = () => {
    setShowDebugPanel(false);
    setIsInfoOpen(false);
    setIsScoresOpen(false);
    setShowSettingsPanel((value) => !value);
  };

  const updateSetting = <K extends keyof BotSettings>(key: K, value: BotSettings[K]) => {
    onBotSettingsChange({ ...botSettings, [key]: value });
  };

  const handleManualBotStep = async () => {
    if (manualBotStepLockRef.current) {
      return;
    }

    manualBotStepLockRef.current = true;
    setManualBotStepPending(true);

    try {
      await onRunBotStep();
    } finally {
      manualBotStepLockRef.current = false;
      setManualBotStepPending(false);
    }
  };

  const renderRangeControl = (
    key: keyof BotSettings,
    label: string,
    min: number,
    max: number,
    step: number,
    format?: (value: number) => string
  ) => {
    const value = Number(botSettings[key]);
    return (
      <label className="flex flex-col gap-1.5 rounded-2xl border border-white/10 bg-white/5 p-3">
        <div className="flex items-center justify-between gap-3">
          <span className="text-sm font-medium text-white">{label}</span>
          <span className="text-xs font-semibold text-emerald-300">
            {format ? format(value) : value}
          </span>
        </div>
        <input
          type="range"
          min={min}
          max={max}
          step={step}
          value={value}
          onChange={(event) => updateSetting(key, Number(event.target.value))}
          className="accent-amber-400"
        />
      </label>
    );
  };

  const renderSeat = (position: "bottom" | "left" | "top" | "right", playerId: string) => {
    const player = getPlayer(match, playerId);
    const tableEntry = room.table.find((entry) => entry.playerId === playerId);
    const isTurn = phase === "playing" && turnPlayerId === playerId;
    const isWinning = currentWinningPlayerId === playerId && room.table.length > 1;
    const isManualBotTurn = !!player?.isBot && isTurn && !autoBots && !manualBotStepPending;
    const isBotThinking = !!player?.isBot && isTurn && (autoBots || manualBotStepPending);

    return (
      <div
        key={playerId}
        className={cn(
          "absolute flex flex-col items-center gap-2 transition-all",
          position === "bottom" && "bottom-16 sm:bottom-10 left-1/2 -translate-x-1/2",
          position === "top" && "top-12 sm:top-16 left-1/2 -translate-x-1/2",
          position === "left" && "left-4 top-1/2 -translate-y-1/2",
          position === "right" && "right-4 top-1/2 -translate-y-1/2"
        )}
      >
        <div
          className={cn(
            "px-3 py-1 rounded-full text-xs font-semibold shadow-sm border whitespace-nowrap flex items-center gap-1.5 transition-all duration-300",
            isTurn
              ? "bg-amber-400 text-amber-950 border-amber-500 shadow-[0_0_15px_rgba(251,191,36,0.6)] scale-110"
              : "bg-white/90 text-stone-800 border-stone-200/50"
          )}
        >
          <span>{player?.name}</span>
          <span
            className={cn(
              "rounded px-1.5 py-0.5 text-[10px] font-bold",
              player?.team === "A" ? "bg-blue-100 text-blue-700" : "bg-red-100 text-red-700"
            )}
          >
            {player?.team}
          </span>
          {isBotThinking ? <Loader2 className="h-3.5 w-3.5 animate-spin text-emerald-700" /> : null}
          {player?.isBot && <Bot className="h-3.5 w-3.5" />}
        </div>
      <div
        className={cn(
            "w-14 h-20 sm:w-16 sm:h-24 rounded-lg bg-black/10 flex items-center justify-center transition-all relative",
            isWinning ? "border-2 border-amber-400 shadow-[0_0_15px_rgba(251,191,36,0.6)]" : "border border-white/10"
          )}
        >
          {tableEntry ? (
            <img
              src={cardImage(tableEntry.card)}
              alt={formatCard(tableEntry.card)}
              className="h-full w-full rounded-lg object-contain"
            />
          ) : null}
          {tableEntry?.callWord ? (
            <span className="absolute -bottom-2 left-1/2 -translate-x-1/2 whitespace-nowrap rounded-full bg-amber-400 px-2 py-0.5 text-[10px] font-bold uppercase tracking-wide text-amber-950 shadow-md">
              {tableEntry.callWord}
            </span>
          ) : null}
          {!tableEntry && isBotThinking ? (
            <Loader2 className="h-5 w-5 animate-spin text-emerald-200/80" />
          ) : null}
          {!tableEntry && isManualBotTurn ? (
            <button
              onClick={() => {
                void handleManualBotStep();
              }}
              className="inline-flex items-center justify-center rounded-full bg-amber-400 p-2 text-amber-950 shadow-lg transition hover:bg-amber-300"
              aria-label={`Esegui la mossa di ${player?.name}`}
              title={`Esegui la mossa di ${player?.name}`}
            >
              <Play className="h-4 w-4 fill-current" />
            </button>
          ) : null}
        </div>
        {isManualBotTurn ? (
          <div className="rounded-full border border-white/10 bg-emerald-900/90 px-2.5 py-1 text-[10px] font-semibold text-emerald-100 shadow-md backdrop-blur">
            Bot in attesa
          </div>
        ) : null}
      </div>
    );
  };

  return (
    <div
      className="fixed inset-0 overflow-hidden bg-emerald-950 text-stone-100"
      style={{ backgroundImage: `url('${tableBgUrl}')`, backgroundSize: "cover", backgroundPosition: "center" }}
    >
      <div className="absolute inset-0 bg-emerald-950/78" />

      <div
        className={cn(
          "absolute left-0 right-0 top-0 z-10 flex items-start justify-between gap-3 p-4 pointer-events-none transition-opacity",
          isOverlayOpen && "opacity-0 pointer-events-none"
        )}
      >
        <div className="relative flex flex-col gap-2 items-start pointer-events-auto hud-menu">
          <button
            onClick={(event) => {
              event.stopPropagation();
              setIsScoresOpen((value) => !value);
              setIsInfoOpen(false);
            }}
            className="bg-emerald-900/90 backdrop-blur-md text-white px-4 py-2 rounded-xl text-sm font-medium flex items-center justify-between gap-2 border border-white/10 shadow-lg"
          >
            Punti {isScoresOpen ? <ChevronUp className="w-4 h-4 pointer-events-none" /> : <ChevronDown className="w-4 h-4 pointer-events-none" />}
          </button>

          {isScoresOpen ? (
            <div className="absolute left-0 top-full mt-2 w-40 max-w-[calc(100vw-2rem)] bg-emerald-900/95 backdrop-blur-md rounded-xl p-3 border border-white/10 flex flex-col gap-3 shadow-xl">
              <div className="flex flex-col">
                <span className="text-xs text-emerald-300 font-medium">Squadra A</span>
                <div className="flex items-baseline gap-2 mt-1">
                  <span className="text-2xl font-bold text-white leading-none">{room.scoreTeamA}</span>
                  <span className="text-xs text-emerald-300">+{pointsFromUnits(room.handTeamA)}</span>
                </div>
              </div>
              <div className="h-px bg-white/10 w-full" />
              <div className="flex flex-col">
                <span className="text-xs text-emerald-300 font-medium">Squadra B</span>
                <div className="flex items-baseline gap-2 mt-1">
                  <span className="text-2xl font-bold text-white leading-none">{room.scoreTeamB}</span>
                  <span className="text-xs text-emerald-300">+{pointsFromUnits(room.handTeamB)}</span>
                </div>
              </div>
            </div>
          ) : null}
        </div>

        <div className="relative flex flex-col gap-2 items-end pointer-events-auto hud-menu">
          <button
            onClick={(event) => {
              event.stopPropagation();
              setIsInfoOpen((value) => !value);
              setIsScoresOpen(false);
            }}
            className="bg-emerald-900/90 backdrop-blur-md text-white px-4 py-2 rounded-xl text-sm font-medium flex items-center justify-between gap-2 border border-white/10 shadow-lg"
          >
            {isInfoOpen ? <ChevronUp className="w-4 h-4 pointer-events-none" /> : <ChevronDown className="w-4 h-4 pointer-events-none" />} Info
          </button>

          {isInfoOpen ? (
            <div className="absolute right-0 top-full mt-2 w-72 max-w-[calc(100vw-2rem)] rounded-2xl border border-white/10 bg-emerald-900/95 p-3 shadow-2xl backdrop-blur-md">
              <div className="rounded-xl border border-white/10 bg-white/5 p-3 text-right">
                <div className="text-sm font-bold text-white">Mano {room.handNumber}</div>
                <div className="mt-1 text-xs text-emerald-200">
                  {room.briscolaSuit
                    ? `Briscola: ${SUITS.find((suit) => suit.key === room.briscolaSuit)?.label}`
                    : "Briscola non scelta"}
                  {" | "}
                  Turno: {currentPlayer?.name ?? "--"}
                </div>
              </div>

              <div className="mt-3 grid grid-cols-1 gap-2 text-left">
                <button
                  onClick={toggleHandsModal}
                  className="rounded-xl border border-white/10 bg-emerald-800/80 px-3 py-2 text-xs font-semibold text-emerald-100"
                >
                  <span className="inline-flex items-center gap-1.5">
                    {showDebugPanel ? <EyeOff className="h-4 w-4" /> : <Eye className="h-4 w-4" />}
                    {showDebugPanel ? "Chiudi mani" : "Mostra mani"}
                  </span>
                </button>
                <button
                  onClick={toggleSettingsModal}
                  className="rounded-xl border border-white/10 bg-emerald-800/80 px-3 py-2 text-xs font-semibold text-emerald-100"
                >
                  <span className="inline-flex items-center gap-1.5">
                    <Settings2 className="h-4 w-4" />
                    {showSettingsPanel ? "Chiudi settaggi" : "Settaggi bot"}
                  </span>
                </button>
                <button
                  onClick={() => onToggleAutoBots(!autoBots)}
                  className={cn(
                    "rounded-xl border px-3 py-2 text-xs font-semibold",
                    autoBots
                      ? "border-emerald-300/30 bg-emerald-300 text-emerald-950"
                      : "border-white/10 bg-emerald-800/80 text-emerald-100"
                  )}
                >
                  {autoBots ? "Auto bot attivo" : "Auto bot disattivo"}
                </button>
                <button
                  onClick={() => {
                    onNewMatch();
                    setIsInfoOpen(false);
                  }}
                  className="rounded-xl border border-white/10 bg-emerald-800/80 px-3 py-2 text-xs font-semibold text-emerald-100"
                >
                  <span className="inline-flex items-center gap-1.5">
                    <RotateCcw className="h-4 w-4" />
                    Nuova partita
                  </span>
                </button>
                <button
                  onClick={() => {
                    onExit();
                    setIsInfoOpen(false);
                  }}
                  className="rounded-xl border border-white/10 bg-emerald-800/80 px-3 py-2 text-xs font-semibold text-emerald-100"
                >
                  <span className="inline-flex items-center gap-1.5">
                    <LogOut className="h-4 w-4" />
                    Esci
                  </span>
                </button>
              </div>
            </div>
          ) : null}
        </div>
      </div>

      <div className="relative flex h-full min-h-0 flex-col">
      {showDebugPanel ? (
          <div className="fixed inset-0 z-50 bg-black/55 backdrop-blur-sm p-3 sm:p-4" onClick={() => setShowDebugPanel(false)}>
            <div
              className="mx-auto mt-14 sm:mt-16 flex h-[calc(100%-3.5rem)] sm:h-[calc(100%-4rem)] max-h-[720px] w-full max-w-5xl flex-col overflow-hidden rounded-[28px] border border-white/10 bg-emerald-950/95 shadow-2xl"
              onClick={(event) => event.stopPropagation()}
            >
              <div className="flex items-center justify-between border-b border-white/10 px-4 py-3">
                <div className="flex items-center gap-2 text-sm font-semibold text-emerald-100">
                  <BrainCircuit className="h-4 w-4 text-amber-300" />
                  Mani visibili
                </div>
                <button
                  onClick={() => setShowDebugPanel(false)}
                  className="rounded-full border border-white/10 p-1.5 text-emerald-100 transition hover:bg-white/10"
                >
                  <X className="h-4 w-4" />
                </button>
              </div>

              <div className="grid flex-1 gap-4 overflow-y-auto p-4 md:grid-cols-2">
                {visibleHands.map((player) => (
                  <div key={player.id} className="rounded-2xl border border-white/10 bg-white/5 p-3">
                    <div className="mb-2 flex items-center justify-between text-sm font-semibold text-white">
                      <span>{player.name}</span>
                      <span className="text-xs text-emerald-300">{player.hand.length} carte</span>
                    </div>
                    <div className="grid grid-cols-5 gap-1.5 sm:gap-2">
                      {player.hand.map((card) => (
                        <div key={`${player.id}-${card}`} className="aspect-[2/3] rounded-lg bg-white/10 p-0.5">
                          <img src={cardImage(card)} alt={formatCard(card)} className="h-full w-full rounded-md object-contain" />
                        </div>
                      ))}
                    </div>
                  </div>
                ))}
              </div>
            </div>
          </div>
        ) : null}

        {showSettingsPanel ? (
          <div className="fixed inset-0 z-50 bg-black/55 backdrop-blur-sm p-3 sm:p-4" onClick={() => setShowSettingsPanel(false)}>
            <div
              className="mx-auto mt-14 sm:mt-16 flex h-[calc(100%-3.5rem)] sm:h-[calc(100%-4rem)] max-h-[720px] w-full max-w-5xl flex-col overflow-hidden rounded-[28px] border border-white/10 bg-emerald-950/95 shadow-2xl"
              onClick={(event) => event.stopPropagation()}
            >
              <div className="flex items-center justify-between border-b border-white/10 px-4 py-3">
                <div className="flex items-center gap-2 text-sm font-semibold text-emerald-100">
                  <Settings2 className="h-4 w-4 text-amber-300" />
                  Parametri bot
                </div>
                <div className="flex items-center gap-2">
                  <button
                    onClick={onResetBotSettings}
                    className="rounded-xl border border-white/10 px-3 py-1.5 text-xs font-semibold text-emerald-100 transition hover:bg-white/10"
                  >
                    Reset
                  </button>
                  <button
                    onClick={() => setShowSettingsPanel(false)}
                    className="rounded-full border border-white/10 p-1.5 text-emerald-100 transition hover:bg-white/10"
                  >
                    <X className="h-4 w-4" />
                  </button>
                </div>
              </div>

              <div className="grid flex-1 gap-3 overflow-y-auto p-4 md:grid-cols-2 xl:grid-cols-3">
                {renderRangeControl("iterations", "Simulazioni MCTS", 80, 1200, 40)}
                {renderRangeControl("maxDepth", "Profondita massima", 20, 80, 5)}
                {renderRangeControl("explorationC", "Esplorazione", 0.6, 2.2, 0.1, (value) => value.toFixed(1))}
                {renderRangeControl("rolloutCount", "Rollout per foglia", 1, 4, 1)}
                {renderRangeControl("blendRolloutAndValue", "Peso value model", 0, 0.8, 0.05, (value) => value.toFixed(2))}
                {renderRangeControl("briscolaLengthWeight", "Peso lunghezza briscola", 0.2, 1.8, 0.1, (value) => value.toFixed(1))}
                {renderRangeControl("losingPointPenalty", "Penalita regalo punti", 1, 4, 0.1, (value) => value.toFixed(1))}
                {renderRangeControl("riskyAcePenalty", "Penalita assi rischiosi", 0, 4, 0.1, (value) => value.toFixed(1))}
                {renderRangeControl("winnerContinuationBonus", "Bonus continua seme", 0, 2, 0.1, (value) => value.toFixed(1))}
              </div>
            </div>
          </div>
        ) : null}

        <div className="flex-1 relative min-h-0">
          {renderSeat("top", seatMap.top)}
          {renderSeat("left", seatMap.left)}
          {renderSeat("right", seatMap.right)}
          {renderSeat("bottom", seatMap.bottom)}

          {phase === "trick_end" && room.trickWinnerId ? (
            <div className="absolute left-1/2 top-1/2 z-30 -translate-x-1/2 -translate-y-1/2 rounded-3xl border border-amber-400/40 bg-emerald-900/95 px-6 py-4 text-center shadow-2xl backdrop-blur">
              <div className="text-xs uppercase tracking-[0.2em] text-amber-300">Presa</div>
              <div className="mt-2 text-xl font-serif font-bold text-white">
                Vince {getPlayer(match, room.trickWinnerId)?.name}
              </div>
            </div>
          ) : null}

          {phase === "hand_end" ? (
            <div className="absolute left-1/2 top-1/2 z-30 -translate-x-1/2 -translate-y-1/2 rounded-[32px] border border-amber-400/35 bg-emerald-900/95 p-6 text-center shadow-2xl backdrop-blur">
              <div className="text-sm uppercase tracking-[0.24em] text-amber-300">Fine mano</div>
              <div className="mt-3 text-2xl font-serif font-bold text-white">Mano {room.handNumber}</div>
              <div className="mt-4 flex gap-8 text-white">
                <div>
                  <div className="text-sm text-emerald-300">Squadra A</div>
                  <div className="text-3xl font-bold">+{pointsFromUnits(room.handTeamA)}</div>
                </div>
                <div>
                  <div className="text-sm text-emerald-300">Squadra B</div>
                  <div className="text-3xl font-bold">+{pointsFromUnits(room.handTeamB)}</div>
                </div>
              </div>
            </div>
          ) : null}

          {phase === "choose_briscola" && room.briscolaChooserId !== match.currentUser.uid ? (
            <div className="absolute left-1/2 top-1/2 z-30 -translate-x-1/2 -translate-y-1/2 rounded-3xl border border-white/10 bg-emerald-900/95 px-6 py-4 text-center shadow-2xl backdrop-blur">
              <div className="text-xs uppercase tracking-[0.2em] text-emerald-300">Scelta briscola</div>
              <div className="mt-2 text-lg font-semibold text-white">
                Attesa di {getPlayer(match, room.briscolaChooserId)?.name}
              </div>
              {!autoBots ? (
                <button
                  onClick={() => {
                    void handleManualBotStep();
                  }}
                  disabled={manualBotStepPending}
                  className="mt-4 inline-flex items-center gap-2 rounded-xl bg-amber-400 px-4 py-2 text-sm font-semibold text-amber-950"
                >
                  <Play className="h-4 w-4" />
                  Esegui bot
                </button>
              ) : null}
            </div>
          ) : null}

          {phase === "choose_briscola" && room.briscolaChooserId === match.currentUser.uid ? (
            <div className="absolute inset-0 z-10 flex items-center justify-center bg-black/45 p-4 backdrop-blur-sm">
              <div className="w-full max-w-sm rounded-[32px] bg-white p-6 text-stone-900 shadow-2xl">
                <div className="text-center">
                  <div className="text-xs uppercase tracking-[0.2em] text-emerald-700">Scelta iniziale</div>
                  <h2 className="mt-2 text-2xl font-serif font-bold text-emerald-950">Scegli la briscola</h2>
                </div>
                <div className="mt-6 grid grid-cols-2 gap-3">
                  {SUITS.map((suit) => (
                    <button
                      key={suit.key}
                      onClick={() => onChooseBriscola(suit.key)}
                      className="rounded-2xl border border-emerald-200 bg-emerald-50 px-4 py-4 font-semibold text-emerald-950 transition hover:bg-emerald-100"
                    >
                      {suit.label}
                    </button>
                  ))}
                </div>
              </div>
            </div>
          ) : null}
        </div>

        {room.status !== "ended" ? (
        <div className="relative z-30">
          <button
            onClick={() => setIsHandOpen((value) => !value)}
            className="absolute -top-10 left-1/2 -translate-x-1/2 bg-emerald-800/90 backdrop-blur-md text-white px-4 py-1.5 rounded-t-xl text-xs font-medium flex items-center gap-1 border border-b-0 border-white/10"
          >
            <span className="inline-flex items-center gap-1">
              {isHandOpen ? <ChevronDown className="w-4 h-4 pointer-events-none" /> : <ChevronUp className="w-4 h-4 pointer-events-none" />}
              {isHandOpen ? "Nascondi Mano" : "Mostra Mano"}
            </span>
          </button>

          {isHandOpen ? (
            <div className="bg-emerald-800/90 backdrop-blur-md border-t border-white/10 overflow-hidden">
              <div className="p-2 pb-4 sm:p-4">
              {canCall ? (
                <div className="px-2 pb-3 flex flex-col items-center gap-2">
                <div className="hidden sm:flex items-center gap-2 bg-emerald-900/70 border border-white/10 rounded-full px-3 py-1">
                  <span className="text-[10px] uppercase tracking-[0.18em] text-emerald-200">Parola</span>
                  {CALL_WORDS.map((word) => (
                    <button
                      key={word}
                      onClick={() => setSelectedCallWord(word)}
                      className={cn(
                        "rounded-full border px-3 py-1 text-xs font-semibold transition",
                        selectedCallWord === word
                          ? "border-amber-500 bg-amber-400 text-amber-950"
                          : "border-white/10 bg-emerald-900/80 text-emerald-100"
                      )}
                    >
                      {word}
                    </button>
                  ))}
                  {selectedCallWord ? (
                    <button
                      onClick={() => setSelectedCallWord(null)}
                      className="px-2 py-1 rounded-full text-[11px] font-semibold text-emerald-200 hover:text-white hover:bg-emerald-700/70 border border-white/10 transition-colors"
                    >
                      Annulla
                    </button>
                  ) : null}
                </div>
                </div>
              ) : null}

              {canCall ? (
                <button
                  onClick={() => setIsCallMenuOpen(true)}
                  className="sm:hidden w-full max-w-xs bg-emerald-900/80 border border-white/10 rounded-xl px-4 py-2 text-xs font-semibold flex items-center justify-between text-emerald-100 mx-auto mb-3"
                >
                  <span>{selectedCallWord ? `Parola: ${selectedCallWord}` : "Scegli parola"}</span>
                  <ChevronUp className="w-4 h-4" />
                </button>
              ) : null}

              <div className="grid grid-cols-5 lg:flex lg:flex-row lg:flex-nowrap lg:justify-center gap-1.5 sm:gap-2 max-w-md md:max-w-xl lg:max-w-none mx-auto px-2">
                {sortedHand.map((card) => {
                  const playable = isCardPlayable(card);
                  return (
                    <button
                      key={card}
                      onClick={() => handleCardClick(card)}
                      className={cn(
                        "relative w-full lg:w-20 xl:w-24 aspect-[2/3] rounded-lg md:rounded-xl bg-white p-0.5 md:p-1 shadow-md md:shadow-lg transition-all duration-200 shrink-0",
                        playable ? "cursor-pointer ring-2 ring-amber-400 shadow-amber-400/20" : "opacity-80 grayscale-[50%]",
                        selectedCardToPlay === card && "ring-4 ring-emerald-500 shadow-emerald-500/50 -translate-y-2"
                      )}
                    >
                      <img src={cardImage(card)} alt={formatCard(card)} className="w-full h-full object-contain rounded-lg pointer-events-none" />
                      {selectedCardToPlay === card ? (
                        <div className="absolute inset-0 bg-black/40 rounded-xl flex items-center justify-center backdrop-blur-[1px]">
                          <span className="bg-emerald-500 text-white text-xs font-bold px-3 py-1.5 rounded-full shadow-lg">Gioca</span>
                        </div>
                      ) : null}
                    </button>
                  );
                })}
              </div>
            </div>
            </div>
          ) : null}
        </div>
        ) : null}
      </div>

      {canCall && isCallMenuOpen ? (
        <div
          className="fixed inset-0 z-40 sm:hidden bg-black/40 backdrop-blur-[2px] flex items-end"
          onClick={() => setIsCallMenuOpen(false)}
        >
          <div
            className="w-full bg-emerald-900 text-white rounded-t-3xl p-4 border-t border-white/10"
            onClick={(event) => event.stopPropagation()}
          >
            <div className="flex items-center justify-between mb-3">
              <span className="text-xs uppercase tracking-wider text-emerald-200">Scegli parola</span>
              {selectedCallWord ? (
                <button
                  onClick={() => {
                    setSelectedCallWord(null);
                    setIsCallMenuOpen(false);
                  }}
                  className="px-2.5 py-1 rounded-full text-[11px] font-semibold border border-red-400/40 bg-red-500/80 text-white"
                >
                  Nessuna
                </button>
              ) : null}
            </div>
            <div className="grid grid-cols-2 gap-2">
              {CALL_WORDS.map((word) => (
                <button
                  key={word}
                  onClick={() => {
                    setSelectedCallWord(word);
                    setIsCallMenuOpen(false);
                  }}
                  className={cn(
                    "py-3 rounded-2xl text-sm font-semibold border transition-colors",
                    selectedCallWord === word
                      ? "bg-amber-400 text-amber-950 border-amber-500"
                      : "bg-emerald-800/70 text-emerald-100 border-white/10"
                  )}
                >
                  {word}
                </button>
              ))}
            </div>
          </div>
        </div>
      ) : null}

      {room.status === "ended" ? (
        <div className="absolute inset-0 z-40 flex items-center justify-center bg-black/70 p-4 backdrop-blur-sm">
          <div className="w-full max-w-md rounded-[32px] border border-amber-400/30 bg-emerald-900 p-8 text-center shadow-2xl">
            <div className="text-xs uppercase tracking-[0.24em] text-amber-300">Partita terminata</div>
            <h2 className="mt-3 text-3xl font-serif font-bold text-white">
              {room.scoreTeamA > room.scoreTeamB
                ? "Vince la Squadra A"
                : room.scoreTeamB > room.scoreTeamA
                  ? "Vince la Squadra B"
                  : "Pareggio"}
            </h2>
            <div className="mt-6 flex justify-center gap-10 text-white">
              <div>
                <div className="text-sm text-emerald-300">Squadra A</div>
                <div className="text-4xl font-bold">{room.scoreTeamA}</div>
              </div>
              <div>
                <div className="text-sm text-emerald-300">Squadra B</div>
                <div className="text-4xl font-bold">{room.scoreTeamB}</div>
              </div>
            </div>
            <div className="mt-8 flex justify-center gap-3">
              <button
                onClick={onNewMatch}
                className="rounded-2xl bg-amber-400 px-5 py-3 font-semibold text-amber-950"
              >
                Rigioca
              </button>
              <button
                onClick={onExit}
                className="rounded-2xl border border-white/15 px-5 py-3 font-semibold text-white"
              >
                Torna al menu
              </button>
            </div>
            <div className="mt-5 text-sm text-emerald-200/85">
              Ritorno automatico al menu locale tra pochi secondi.
            </div>
          </div>
        </div>
      ) : null}
    </div>
  );
}

