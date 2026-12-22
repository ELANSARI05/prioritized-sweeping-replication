import unittest
from collections import deque
from replication.maze import Maze
from replication.agents import RandomDyna, PrioritizedSweeping
from replication.evaluation import convergence, optimal_actions
from run import trial


class TestReplication(unittest.TestCase):
    def test_maps_and_dp_against_shortest_paths(self):
        for label, count in [(15, 16), (117, 117)]:
            m = Maze(label)
            self.assertEqual(len(m.cells), count)
            dist = {m.goal: 0}
            q = deque([m.goal])
            while q:
                s = q.popleft()
                for d in m.next[s]:
                    if d not in dist:
                        dist[d] = dist[s]+1
                        q.append(d)
            self.assertEqual(len(dist), count)
            for s, valid in enumerate(optimal_actions(m)):
                distances = [dist[d] for d in m.next[s]]
                self.assertEqual(valid, {a for a, x in enumerate(distances)
                                         if x == min(distances)})

    def test_reset_is_external(self):
        m = Maze(15)
        self.assertEqual(m.step(m.start, 2), (m.start, 0, False))
        for i in range(10):
            self.assertEqual(m.step(m.goal, 1), (m.goal, 100, i == 9))
        self.assertEqual(m.visits, 0)

    def test_windows(self):
        self.assertIsNone(convergence([1]*999))
        self.assertEqual(convergence([0]*20+[1]*980), 0)
        self.assertIsNone(convergence([0]*21+[1]*979))
        self.assertEqual(convergence([0]*170+[1]*1500), 150)
        self.assertEqual(convergence([1]*1000+[0]*21+[1]*1000), 1001)

    def test_queue_promotions_and_budget(self):
        p = PrioritizedSweeping(0, budget=1)
        p.promote(4, 0.001)
        self.assertFalse(p.pending)
        p.promote(4, 7)
        p.promote(4, 3)
        self.assertEqual(p.pending[4][0], 7)
        p.observe(4, 0, 0, 5)
        self.assertEqual(p.backups, 1)
        self.assertNotIn(4, p.pending)
        self.assertIn((4, 0), p.pred[5])

    def test_backward_propagation(self):
        p = PrioritizedSweeping(0, budget=2)
        for a in range(4):
            p.observe(0, a, 0, 1)
        for a in range(4):
            p.observe(1, a, 0, 2)
        self.assertAlmostEqual(p.values[1], .99*p.upper)
        self.assertAlmostEqual(p.values[0], .99**2*p.upper)

    def test_optimism_and_backup_count(self):
        p = RandomDyna(1)
        p.observe(0, 0, 0, 1)
        self.assertEqual(p.backups, 10)
        self.assertEqual(p.scores(0)[1:], [p.upper]*3)
        self.assertLess(p.scores(0)[0], p.upper)

    def test_one_backup_gives_identical_behavior(self):
        # With only one backup both methods must update the real source.
        for label in (15, 117):
            maze = Maze(label)
            ps = PrioritizedSweeping(seed=0, budget=1)
            dyna = RandomDyna(seed=0, budget=1)
            state = maze.start
            for step in range(1000):
                action = ps.act(state)
                self.assertEqual(action, dyna.act(state))
                dest, reward, reset = maze.step(state, action)
                for agent in (ps, dyna):
                    agent.observe(state, action, reward, dest)
                    self.assertEqual(agent.backups, step + 1)
                self.assertEqual(ps.values, dyna.values)
                state = maze.start if reset else dest

    def test_replay_and_bound(self):
        for method in ['PS','Dyna-opt*']:
            args = (15, method, 3, 1200, 10)
            row, flags = trial(*args)
            self.assertEqual(trial(*args), (row, flags))
            self.assertLessEqual(row['total_backups'], 12000)


if __name__ == '__main__':
    unittest.main()
