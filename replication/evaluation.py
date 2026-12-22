def optimal_actions(maze, gamma=0.99, theta=1e-8):

    n_states = len(maze.cells)

    values = [0.0] * n_states

    # Value iteration
    while True:

        delta = 0
        new_values = []

        for state in range(n_states):

            action_values = []

            for dest in maze.next[state]:

                reward = 100 if dest == maze.goal else 0

                value = reward + gamma * values[dest]

                action_values.append(value)

            best_value = max(action_values)

            new_values.append(best_value)

            delta = max(delta, abs(best_value - values[state]))

        values = new_values

        if delta < theta:
            break

    # Extract all optimal actions
    policy = []

    for state in range(n_states):

        action_values = []

        for dest in maze.next[state]:

            reward = 100 if dest == maze.goal else 0

            value = reward + gamma * values[dest]

            action_values.append(value)

        best_value = max(action_values)

        best_actions = {
            a for a, value in enumerate(action_values)
            if abs(value - best_value) < 1e-7
        }

        policy.append(best_actions)

    return policy


def convergence(flags, window=1000, threshold=980):

    if len(flags) < window:
        return None

    count = sum(flags[:window])

    last_failure = -1

    if count < threshold:
        last_failure = 0

    for i in range(window, len(flags)):

        # Remove the oldest decision
        count -= flags[i - window]

        # Include the newest decision
        count += flags[i]

        if count < threshold:
            last_failure = i - window + 1

    convergence_time = last_failure + 1

    # No complete passing window remains
    if convergence_time > len(flags) - window:
        return None

    return convergence_time