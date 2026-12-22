export interface SearchConfig {
  iterations: number;
  explorationC: number;
  maxDepth: number;
  rolloutCount: number;
  blendRolloutAndValue: number;
}

export interface SearchableState<Action extends string> {
  clone(): SearchableState<Action>;
  currentPlayer(): string;
  legalActions(): Action[];
  applyAction(action: Action): void;
  isTerminal(): boolean;
  teamReward(playerId: string): number;
  observationKey(playerId: string): string;
  redeterminizeToPlayerView(playerId: string, rng: () => number): SearchableState<Action>;
}

export interface PolicyModel<State extends SearchableState<Action>, Action extends string> {
  getPriors(state: State, actions: Action[], playerId: string): Record<Action, number>;
}

export interface RolloutPolicy<State extends SearchableState<Action>, Action extends string> {
  select(state: State, actions: Action[], playerId: string): Action;
}

export interface ValueModel<State extends SearchableState<Action>, Action extends string> {
  evaluate(state: State, playerId: string): number;
}

class Node<Action extends string> {
  N = 0;
  W = 0;
  children: Record<Action, Node<Action>> = {} as Record<Action, Node<Action>>;
  prior: Partial<Record<Action, number>> = {};

  Q() {
    return this.N > 0 ? this.W / this.N : 0;
  }
}

export interface SearchChildDebug<Action extends string> {
  action: Action;
  visits: number;
  value: number;
  prior: number;
}

export interface SearchResult<Action extends string> {
  bestAction: Action;
  debug: SearchChildDebug<Action>[];
}

function average(values: number[]) {
  if (!values.length) return 0;
  return values.reduce((sum, value) => sum + value, 0) / values.length;
}

export class UniformPolicy<
  State extends SearchableState<Action>,
  Action extends string,
> implements PolicyModel<State, Action>
{
  getPriors(_state: State, actions: Action[]) {
    const value = 1 / actions.length;
    return actions.reduce<Record<Action, number>>((acc, action) => {
      acc[action] = value;
      return acc;
    }, {} as Record<Action, number>);
  }
}

export class UniformRollout<
  State extends SearchableState<Action>,
  Action extends string,
> implements RolloutPolicy<State, Action>
{
  select(_state: State, actions: Action[]) {
    return actions[Math.floor(Math.random() * actions.length)];
  }
}

export class NoValueModel<
  State extends SearchableState<Action>,
  Action extends string,
> implements ValueModel<State, Action>
{
  evaluate(_state: State, _playerId: string) {
    return 0;
  }
}

export class PUCTSearch<State extends SearchableState<Action>, Action extends string> {
  private readonly tree = new Map<string, Node<Action>>();

  constructor(
    private readonly config: SearchConfig,
    private readonly policy: PolicyModel<State, Action> = new UniformPolicy<State, Action>(),
    private readonly rollout: RolloutPolicy<State, Action> = new UniformRollout<State, Action>(),
    private readonly valueModel: ValueModel<State, Action> = new NoValueModel<State, Action>()
  ) {}

  search(rootState: State, rootPlayer: string): SearchResult<Action> {
    const rootKey = rootState.observationKey(rootPlayer);
    if (!this.tree.has(rootKey)) {
      this.tree.set(rootKey, new Node<Action>());
    }

    const rootActions = rootState.legalActions();
    if (rootActions.length === 1) {
      return {
        bestAction: rootActions[0],
        debug: [{ action: rootActions[0], visits: 1, value: 0, prior: 1 }],
      };
    }

    for (let i = 0; i < this.config.iterations; i += 1) {
      const determinized = rootState.redeterminizeToPlayerView(rootPlayer, Math.random) as State;
      this.simulate(determinized, rootPlayer, 0);
    }

    const rootNode = this.tree.get(rootKey);
    if (!rootNode) {
      throw new Error("Nodo radice assente dopo la ricerca.");
    }

    const debug = Object.entries<Node<Action>>(rootNode.children)
      .map(([action, child]) => ({
        action: action as Action,
        visits: child.N,
        value: child.Q(),
        prior: rootNode.prior[action as Action] ?? 0,
      }))
      .sort((left, right) => right.visits - left.visits);

    if (!debug.length) {
      const fallback = rootActions[0];
      return {
        bestAction: fallback,
        debug: [{ action: fallback, visits: 1, value: 0, prior: 1 / rootActions.length }],
      };
    }

    return { bestAction: debug[0].action, debug };
  }

  private expandNode(node: Node<Action>, state: State, actions: Action[], playerId: string) {
    const priors = this.policy.getPriors(state, actions, playerId);
    for (const action of actions) {
      node.prior[action] = priors[action] ?? 0;
      if (!node.children[action]) {
        node.children[action] = new Node<Action>();
      }
    }
  }

  private simulate(state: State, rootPlayer: string, depth: number): number {
    if (state.isTerminal()) {
      return state.teamReward(rootPlayer);
    }

    if (depth >= this.config.maxDepth) {
      return this.valueModel.evaluate(state, rootPlayer);
    }

    const playerId = state.currentPlayer();
    const key = state.observationKey(rootPlayer);
    let node = this.tree.get(key);
    const actions = state.legalActions();

    if (!actions.length) {
      return this.valueModel.evaluate(state, rootPlayer);
    }

    if (!node) {
      node = new Node<Action>();
      this.tree.set(key, node);
      this.expandNode(node, state, actions, playerId);
      return this.evaluateLeaf(state, rootPlayer, depth);
    }

    const hasUnseenAction = actions.some((action) => !node.children[action]);
    if (!Object.keys(node.children).length || hasUnseenAction) {
      this.expandNode(node, state, actions, playerId);
      return this.evaluateLeaf(state, rootPlayer, depth);
    }

    let bestAction = actions[0];
    let bestScore = Number.NEGATIVE_INFINITY;
    for (const action of actions) {
      const child = node.children[action];
      const prior = node.prior[action] ?? 0;
      const exploration =
        this.config.explorationC * prior * Math.sqrt(node.N + 1) / (1 + child.N);
      const score = child.Q() + exploration;
      if (score > bestScore) {
        bestScore = score;
        bestAction = action;
      }
    }

    state.applyAction(bestAction);
    const value = this.simulate(state, rootPlayer, depth + 1);

    const child = node.children[bestAction];
    child.N += 1;
    child.W += value;
    node.N += 1;
    node.W += value;
    return value;
  }

  private evaluateLeaf(state: State, rootPlayer: string, depth: number) {
    const rolloutValue = average(
      Array.from({ length: this.config.rolloutCount }, () =>
        this.rolloutToDepth(state.clone() as State, rootPlayer, depth)
      )
    );
    const valueEstimate = this.valueModel.evaluate(state, rootPlayer);
    const blend = this.config.blendRolloutAndValue;
    return rolloutValue * (1 - blend) + valueEstimate * blend;
  }

  private rolloutToDepth(state: State, rootPlayer: string, depth: number) {
    let currentDepth = depth;
    while (!state.isTerminal() && currentDepth < this.config.maxDepth) {
      const actions = state.legalActions();
      if (!actions.length) break;
      const playerId = state.currentPlayer();
      const action = this.rollout.select(state, actions, playerId);
      state.applyAction(action);
      currentDepth += 1;
    }

    if (state.isTerminal()) {
      return state.teamReward(rootPlayer);
    }

    return this.valueModel.evaluate(state, rootPlayer);
  }
}
