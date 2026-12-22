from random import Random
import heapq

class Planner:

    def __init__(self, seed, budget=10, gamma=0.99,
                 optimistic_reward=200):

        self.rng = Random(seed)
        self.planning_rng = Random(seed + 1000000)

        self.budget = budget
        self.gamma = gamma

        self.upper = optimistic_reward / (1 - gamma)

        self.model = {}
        self.values = {}
        self.states = []

        self.backups = 0

    def scores(self, state):

        action_values = []

        for action in range(4):

            if state not in self.model or self.model[state][action] is None:
                value = self.upper

            else:
                reward, dest = self.model[state][action]

                value = reward + self.gamma * self.values[dest]

            action_values.append(value)

        return action_values

    def act(self, state):

        scores = self.scores(state)

        best_value = max(scores)

        best_actions = [
            a for a, value in enumerate(scores)
            if value == best_value
        ]

        return self.rng.choice(best_actions)

    def observe(self, state, action, reward, dest):

        # Register newly discovered states
        for cell in (state, dest):

            if cell not in self.model:

                self.states.append(cell)

                self.model[cell] = [None] * 4

                self.values[cell] = self.upper

        # Update the learned environment model
        self.model[state][action] = (reward, dest)

        # Perform planning
        self.plan(state, action, dest)

    def backup(self, state):

        old_value = self.values[state]

        self.values[state] = max(self.scores(state))

        self.backups += 1

        return abs(self.values[state] - old_value)

    def plan(self, state, action, dest):
        raise NotImplementedError


class RandomDyna(Planner):

    def plan(self, state, action, dest):

        # Update the state of the real interaction
        self.backup(state)

        # Perform additional planning updates
        for _ in range(self.budget - 1):

            sampled_state = self.planning_rng.choice(self.states)

            self.backup(sampled_state)


class PrioritizedSweeping(Planner):

    threshold = 1e-3

    def __init__(self, *args, **kwargs):

        super().__init__(*args, **kwargs)

        self.pred = {}
        self.heap = []
        self.pending = {}
        self.ticket = 0

    def promote(self, state, priority):

        if priority <= self.threshold:
            return

        if state in self.pending:

            current_priority = self.pending[state][0]

            if priority <= current_priority:
                return

        self.ticket += 1

        self.pending[state] = (priority, self.ticket)

        heapq.heappush(
            self.heap,
            (-priority, self.ticket, state)
        )

    def plan(self, state, action, dest):

        # Register the predecessor
        if dest not in self.pred:
            self.pred[dest] = {}

        self.pred[dest][state, action] = True

        # Give the observed state maximum priority
        self.promote(state, float("inf"))

        done = 0

        while self.heap and done < self.budget:

            neg_priority, ticket, s = heapq.heappop(self.heap)

            # Ignore obsolete queue entries
            if self.pending.get(s) != (-neg_priority, ticket):
                continue

            del self.pending[s]

            # Perform a Bellman backup
            change = self.backup(s)

            done += 1

            # Propagate priorities to predecessors
            for prev, a in self.pred.get(s, {}):

                self.promote(prev, change)