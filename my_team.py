# my_team.py
# ---------------
# Licensing Information: Please do not distribute or publish solutions to this
# project. You are free to use and extend these projects for educational
# purposes. The Pacman AI projects were developed at UC Berkeley, primarily by
# John DeNero (denero@cs.berkeley.edu) and Dan Klein (klein@cs.berkeley.edu).
# For more info, see http://inst.eecs.berkeley.edu/~cs188/sp09/pacman.html

import random
from collections import deque

import contest.util as util
from contest.capture_agents import CaptureAgent
from contest.game import Directions, Actions


#################
# Team creation #
#################

def create_team(first_index, second_index, is_red,
                first='AttackAgent', second='DefendAgent', num_training=0):
    """First agent attacks, second defends."""
    return [eval(first)(first_index), eval(second)(second_index)]


##################
# Shared helpers #
##################

class TeamMemory:
    """Data shared by both agents of a team."""

    def __init__(self):
        self.initialized = False
        self.beliefs = {}
        self.targets = {}
        self.roles = {}


_MEMORY = {}  # per team (is_red)


def _memory(is_red):
    if is_red not in _MEMORY:
        _MEMORY[is_red] = TeamMemory()
    return _MEMORY[is_red]


SCARED_SAFE = 5
SIGHT = 5
NOISE = 6


class BaseAgent(CaptureAgent):

    def register_initial_state(self, game_state):
        CaptureAgent.register_initial_state(self, game_state)
        self.start = game_state.get_agent_position(self.index)
        self.mem = _memory(self.red)
        if self.index == min(self.get_team(game_state)) or not self.mem.initialized:
            # new game
            self.mem.__init__()
            self._analyse_maze(game_state)
            self.mem.initialized = True
            for opp in self.get_opponents(game_state):
                self.mem.beliefs[opp] = {game_state.get_initial_agent_position(opp): 1.0}
        m = self.mem
        self.walls, self.cells, self.nbrs = m.walls, m.cells, m.nbrs
        self.width, self.height = m.width, m.height
        self.home_cells, self.border = m.home_cells, m.border
        self.depth, self.exit = m.depth, m.exit
        self.last_positions = deque(maxlen=12)
        self.stall = 0
        self.last_carry = 0
        self.total_food = len(self.get_food(game_state).as_list())

    def _analyse_maze(self, game_state):
        m = self.mem
        walls = game_state.get_walls()
        m.walls = walls
        m.width, m.height = walls.width, walls.height
        m.cells = [(x, y) for x in range(m.width) for y in range(m.height) if not walls[x][y]]
        m.nbrs = {}
        for (x, y) in m.cells:
            m.nbrs[(x, y)] = [(nx, ny) for nx, ny in ((x + 1, y), (x - 1, y), (x, y + 1), (x, y - 1))
                              if 0 <= nx < m.width and 0 <= ny < m.height and not walls[nx][ny]]
        mid = m.width // 2
        if self.red:
            m.home_cells = set(c for c in m.cells if c[0] < mid)
            bx, ox = mid - 1, mid
        else:
            m.home_cells = set(c for c in m.cells if c[0] >= mid)
            bx, ox = mid, mid - 1
        m.border = [(bx, y) for y in range(m.height) if not walls[bx][y] and not walls[ox][y]]

        # dead ends: depth and exit cell for each cell
        deg = {c: len(m.nbrs[c]) for c in m.cells}
        removed = set()
        stack = [c for c in m.cells if deg[c] <= 1]
        while stack:
            c = stack.pop()
            if c in removed:
                continue
            removed.add(c)
            for n in m.nbrs[c]:
                if n not in removed:
                    deg[n] -= 1
                    if deg[n] <= 1:
                        stack.append(n)
        core = [c for c in m.cells if c not in removed]
        m.depth = {c: 0 for c in m.cells}
        m.exit = {c: c for c in m.cells}
        if core:
            q = deque(core)
            seen = set(core)
            while q:
                c = q.popleft()
                for n in m.nbrs[c]:
                    if n not in seen:
                        seen.add(n)
                        m.depth[n] = m.depth[c] + 1
                        m.exit[n] = m.exit[c]
                        q.append(n)

    def is_home(self, pos):
        return pos in self.home_cells

    def dist(self, a, b):
        return self.get_maze_distance(a, b)

    def moves_left(self, game_state):
        t = game_state.data.timeleft
        return t // 4 if t is not None else 300

    def action_to(self, game_state, next_cell):
        my_pos = game_state.get_agent_position(self.index)
        for a in game_state.get_legal_actions(self.index):
            dx, dy = Actions.direction_to_vector(a)
            if (int(my_pos[0] + dx), int(my_pos[1] + dy)) == next_cell:
                return a
        return Directions.STOP

    def bfs(self, start, blocked=None, allowed=None):
        """Plain BFS; returns (distance map, first-step map)."""
        dist = {start: 0}
        first = {start: start}
        q = deque([start])
        while q:
            c = q.popleft()
            d = dist[c] + 1
            for n in self.nbrs[c]:
                if n in dist:
                    continue
                if allowed is not None and n not in allowed:
                    continue
                if blocked is not None and blocked(n, d):
                    continue
                dist[n] = d
                first[n] = n if c == start else first[c]
                q.append(n)
        return dist, first

    def safe_bfs(self, start, threats):
        """BFS avoiding cells a ghost reaches first."""
        if not threats:
            return self.bfs(start)

        def blocked(cell, d):
            if self.is_home(cell):
                return False
            for g in threats:
                if self.dist(g, cell) <= d:
                    return True
            return False
        return self.bfs(start, blocked)

    def update_beliefs(self, game_state):
        mem = self.mem
        my_pos = game_state.get_agent_position(self.index)
        team_pos = [game_state.get_agent_position(i) for i in self.get_team(game_state)]
        noisy = game_state.get_agent_distances()
        prev = self.get_previous_observation()

        # opponent that just moved
        mover = (self.index - 1) % game_state.get_num_agents()
        if mover in mem.beliefs and prev is not None:
            new = util.Counter()
            for p, pr in mem.beliefs[mover].items():
                moves = self.nbrs[p] + [p]
                share = pr / len(moves)
                for n in moves:
                    new[n] += share
            mem.beliefs[mover] = dict(new)

        # eaten food = invader position
        eaten = []
        if prev is not None:
            before = self.get_food_you_are_defending(prev).as_list()
            now = set(self.get_food_you_are_defending(game_state).as_list())
            eaten = [f for f in before if f not in now]
            caps_before = self.get_capsules_you_are_defending(prev)
            caps_now = set(self.get_capsules_you_are_defending(game_state))
            eaten += [c for c in caps_before if c not in caps_now]

        # sonar update
        for opp in self.get_opponents(game_state):
            st = game_state.get_agent_state(opp)
            pos = st.get_position()
            if pos is not None:
                mem.beliefs[opp] = {(int(pos[0]), int(pos[1])): 1.0}
                continue
            b = mem.beliefs.get(opp, {})
            nd = noisy[opp]
            new = {}
            for p, pr in b.items():
                if pr <= 0:
                    continue
                if any(util.manhattan_distance(p, tp) <= SIGHT for tp in team_pos):
                    continue
                if abs(util.manhattan_distance(p, my_pos) - nd) > NOISE:
                    continue
                if st.is_pacman and not self.is_home(p):
                    continue
                if not st.is_pacman and self.is_home(p):
                    continue
                new[p] = pr
            if not new:
                # lost track: reset
                start = game_state.get_initial_agent_position(opp)
                if abs(util.manhattan_distance(start, my_pos) - nd) <= NOISE and not st.is_pacman:
                    new = {start: 1.0}
                else:
                    cand = [p for p in self.cells
                            if abs(util.manhattan_distance(p, my_pos) - nd) <= NOISE
                            and (self.is_home(p) == st.is_pacman)
                            and all(util.manhattan_distance(p, tp) > SIGHT for tp in team_pos)]
                    if not cand:
                        cand = [start]
                    new = {p: 1.0 for p in cand}
            s = sum(new.values())
            mem.beliefs[opp] = {p: v / s for p, v in new.items()}

        for f in eaten:
            best, best_p = None, -1
            for opp in self.get_opponents(game_state):
                if game_state.get_agent_state(opp).get_position() is not None:
                    continue
                if not game_state.get_agent_state(opp).is_pacman:
                    continue
                p = mem.beliefs[opp].get(f, 0) + 1e-6
                if p > best_p:
                    best, best_p = opp, p
            if best is not None:
                mem.beliefs[best] = {f: 1.0}

    def likely_pos(self, opp):
        b = self.mem.beliefs.get(opp)
        if not b:
            return None
        return max(b.items(), key=lambda kv: kv[1])[0]

    def visible_ghosts(self, game_state):
        """(position, scared_timer) of enemy ghosts we can see."""
        res = []
        for opp in self.get_opponents(game_state):
            st = game_state.get_agent_state(opp)
            pos = st.get_position()
            if pos is not None and not st.is_pacman:
                res.append(((int(pos[0]), int(pos[1])), st.scared_timer))
        return res

    def invaders(self, game_state):
        """List of (opp index, position or None, visible flag)."""
        res = []
        for opp in self.get_opponents(game_state):
            st = game_state.get_agent_state(opp)
            if st.is_pacman:
                pos = st.get_position()
                if pos is not None:
                    res.append((opp, (int(pos[0]), int(pos[1])), True))
                else:
                    res.append((opp, self.likely_pos(opp), False))
        return res

    def choose_action(self, game_state):
        self.update_beliefs(game_state)
        my_pos = game_state.get_agent_position(self.index)
        try:
            action = self.decide(game_state)
        except Exception:
            action = None
        legal = game_state.get_legal_actions(self.index)
        if action not in legal:
            non_stop = [a for a in legal if a != Directions.STOP]
            action = random.choice(non_stop or legal)
        self.last_positions.append(my_pos)
        return action

    def offense(self, game_state, return_at, raid=False):
        """Offense logic."""
        my_state = game_state.get_agent_state(self.index)
        my_pos = game_state.get_agent_position(self.index)
        carrying = my_state.num_carrying
        if carrying != self.last_carry or (carrying == 0 and my_state.is_pacman):
            self.stall = 0 if carrying != self.last_carry else self.stall + 1
        else:
            self.stall += 1
        self.last_carry = carrying
        # take more risk when stuck
        margin = 0 if self.stall > 25 else 1
        food = self.get_food(game_state).as_list()
        capsules = self.get_capsules(game_state)
        moves_left = self.moves_left(game_state)

        ghosts = self.visible_ghosts(game_state)
        threats = [g for g, t in ghosts if t <= max(SCARED_SAFE, self.dist(my_pos, g) + 1)]
        scared = [(g, t) for g, t in ghosts if g not in threats]
        min_scared = min([t for _, t in ghosts], default=0) if ghosts else 0
        opp_timers = [game_state.get_agent_state(o).scared_timer for o in self.get_opponents(game_state)]
        all_scared = min(opp_timers) > 8

        dist, first = self.safe_bfs(my_pos, threats)
        home_targets = [c for c in dist if self.is_home(c)]
        home_d = min([dist[c] for c in home_targets], default=None)
        plain_home_d = min(self.dist(my_pos, b) for b in self.border) if not self.is_home(my_pos) else 0

        # food
        mate_target = None
        for i, t in self.mem.targets.items():
            if i != self.index and self.mem.roles.get(i) == 'attack':
                mate_target = t

        def food_safe(f):
            if f not in dist:
                return False
            d = dist[f]
            if not threats:
                return True
            k, e = self.depth[f], self.exit[f]
            if k > 0 and not self.is_home(f):
                return all(self.dist(g, e) > d + k + margin for g in threats)
            return all(self.dist(g, f) > d + margin for g in threats)

        candidates = []
        for f in food:
            if food_safe(f):
                cost = dist[f]
                if mate_target is not None:
                    cost += max(0, 6 - self.dist(f, mate_target)) * 1.5
                candidates.append((cost, f))
        candidates.sort()
        best_food = candidates[0][1] if candidates else None
        best_food_d = dist[best_food] if best_food else None

        # go home?
        food_left = len(food)
        go_home = False
        if carrying > 0:
            if food_left <= 2:
                go_home = True
            elif moves_left <= plain_home_d + 6:
                go_home = True
            elif all_scared and min(opp_timers) > plain_home_d + 4 and carrying < 18:
                go_home = False
            elif carrying >= return_at:
                go_home = True
            elif threats and carrying >= 2 and min(self.dist(my_pos, g) for g in threats) <= 4:
                go_home = True
            elif best_food is None:
                go_home = True
            elif best_food_d is not None and home_d is not None and carrying >= 3 \
                    and best_food_d > home_d + 4:
                go_home = True
        elif moves_left <= plain_home_d + 2 and not self.is_home(my_pos):
            go_home = True

        # capsule when chased
        if threats and capsules:
            close = min(self.dist(my_pos, g) for g in threats)
            cap_opts = [(dist[c], c) for c in capsules if c in dist
                        and all(self.dist(g, c) > dist[c] for g in threats)]
            if cap_opts and (close <= 5 and (go_home or carrying > 0 or best_food is None)):
                cap_opts.sort()
                c = cap_opts[0][1]
                if home_d is None or cap_opts[0][0] <= home_d + 2:
                    self.mem.targets[self.index] = c
                    return self.action_to(game_state, first[c]) if c != my_pos else None

        # eat close scared ghost
        for g, t in scared:
            if g in dist and dist[g] <= 3 and t > dist[g] + 1 and not go_home:
                self.mem.targets[self.index] = g
                return self.action_to(game_state, first[g])

        if go_home:
            if home_d is not None:
                tgt = min(home_targets, key=lambda c: (dist[c], c))
                if tgt == my_pos:
                    return None
                self.mem.targets[self.index] = tgt
                return self.action_to(game_state, first[tgt])
            return self.flee(game_state, threats)

        if best_food is not None:
            self.mem.targets[self.index] = best_food
            return self.action_to(game_state, first[best_food])

        if self.is_home(my_pos):
            return self.wait_at_border(game_state, threats)
        if home_d is not None:
            tgt = min(home_targets, key=lambda c: (dist[c], c))
            return self.action_to(game_state, first[tgt])
        return self.flee(game_state, threats)

    def flee(self, game_state, threats):
        """No safe path: run from ghosts."""
        my_pos = game_state.get_agent_position(self.index)
        best, best_score = None, None
        for a in game_state.get_legal_actions(self.index):
            dx, dy = Actions.direction_to_vector(a)
            n = (int(my_pos[0] + dx), int(my_pos[1] + dy))
            gd = min([self.dist(g, n) for g in threats], default=10)
            if gd <= 1:
                score = -1000 + gd
            else:
                score = gd * 3
                if self.depth[n] > 0 and not self.is_home(n) and self.depth[n] * 2 >= gd:
                    score -= 20
                score -= min(self.dist(n, b) for b in self.border) * 0.5
                if a == Directions.STOP:
                    score -= 2
            if best_score is None or score > best_score:
                best, best_score = a, score
        return best

    def wait_at_border(self, game_state, threats):
        """Entry blocked: pick another crossing."""
        my_pos = game_state.get_agent_position(self.index)
        if not threats:
            threats = [p for p in (self.likely_pos(o) for o in self.get_opponents(game_state)) if p]
        best = max(self.border, key=lambda b: (min([self.dist(b, g) for g in threats], default=0)
                                              - 0.5 * self.dist(my_pos, b)))
        if best == my_pos:
            return Directions.STOP
        dist, first = self.bfs(my_pos, allowed=self.home_cells)
        if best in dist:
            return self.action_to(game_state, first[best])
        return None

    def defense(self, game_state):
        my_state = game_state.get_agent_state(self.index)
        my_pos = game_state.get_agent_position(self.index)
        invaders = self.invaders(game_state)
        home_dist, home_first = self.bfs(my_pos, allowed=self.home_cells | {my_pos})

        if invaders:
            def key(inv):
                _, p, vis = inv
                d = home_dist.get(p, self.dist(my_pos, p) + 5) if p else 99
                return (not vis, d)
            _, target, visible = min(invaders, key=key)
            if target is None:
                return self.patrol(game_state, home_dist, home_first)
            if my_state.scared_timer > 0:
                return self.shadow(game_state, target)
            self.mem.targets[self.index] = target
            if target in home_dist and target != my_pos:
                return self.action_to(game_state, home_first[target])
            dist, first = self.bfs(my_pos)
            if target in dist and target != my_pos:
                return self.action_to(game_state, first[target])
        return self.patrol(game_state, home_dist, home_first)

    def shadow(self, game_state, target):
        """Scared: keep distance 2."""
        my_pos = game_state.get_agent_position(self.index)
        best, best_score = None, None
        for a in game_state.get_legal_actions(self.index):
            dx, dy = Actions.direction_to_vector(a)
            n = (int(my_pos[0] + dx), int(my_pos[1] + dy))
            d = self.dist(n, target)
            score = -abs(d - 2) * 2 - (100 if d <= 1 else 0)
            if not self.is_home(n):
                score -= 5
            if best_score is None or score > best_score:
                best, best_score = a, score
        return best

    def patrol(self, game_state, home_dist, home_first):
        """Guard the likely crossing."""
        my_pos = game_state.get_agent_position(self.index)
        defending = self.get_food_you_are_defending(game_state).as_list()
        enemy_pos = [p for p in (self.likely_pos(o) for o in self.get_opponents(game_state)) if p]
        if not enemy_pos:
            enemy_pos = [game_state.get_initial_agent_position(o) for o in self.get_opponents(game_state)]

        def score(b):
            s = min(self.dist(b, e) for e in enemy_pos)
            if defending:
                s += 0.3 * min(self.dist(b, f) for f in defending)
            return s
        target = min(self.border, key=score)
        self.mem.targets[self.index] = target
        if target == my_pos:
            return Directions.STOP
        if target in home_dist:
            return self.action_to(game_state, home_first[target])
        dist, first = self.bfs(my_pos)
        return self.action_to(game_state, first[target]) if target in dist else None


##########
# Agents #
##########

class AttackAgent(BaseAgent):

    def decide(self, game_state):
        self.mem.roles[self.index] = 'attack'
        my_state = game_state.get_agent_state(self.index)
        my_pos = game_state.get_agent_position(self.index)

        # kill close invader
        if not my_state.is_pacman and my_state.scared_timer == 0:
            for _, p, vis in self.invaders(game_state):
                if vis and self.dist(my_pos, p) <= 3:
                    dist, first = self.bfs(my_pos, allowed=self.home_cells | {my_pos})
                    if p in dist and p != my_pos:
                        return self.action_to(game_state, first[p])

        food_left = len(self.get_food(game_state).as_list())
        return_at = 6 if food_left > 8 else 3
        return self.offense(game_state, return_at)


class DefendAgent(BaseAgent):

    def decide(self, game_state):
        my_state = game_state.get_agent_state(self.index)
        my_pos = game_state.get_agent_position(self.index)
        invaders = self.invaders(game_state)
        score = self.get_score(game_state)

        if invaders:
            if my_state.is_pacman and my_state.num_carrying > 0:
                inv_d = min((self.dist(my_pos, p) for _, p, _ in invaders if p), default=99)
                if inv_d > 10:
                    self.mem.roles[self.index] = 'attack'
                    return self.offense(game_state, return_at=1)
            self.mem.roles[self.index] = 'defend'
            return self.defense(game_state)

        # no invaders: raid if not far ahead
        moves_left = self.moves_left(game_state)
        enemy_near_border = False
        for o in self.get_opponents(game_state):
            p = self.likely_pos(o)
            if p is not None and min(self.dist(p, b) for b in self.border) <= 4:
                enemy_near_border = True
        if score < 6 and moves_left > 30 and (not enemy_near_border or my_state.is_pacman):
            self.mem.roles[self.index] = 'attack'
            return self.offense(game_state, return_at=2, raid=True)

        if my_state.is_pacman and my_state.num_carrying > 0:
            self.mem.roles[self.index] = 'attack'
            return self.offense(game_state, return_at=1)
        self.mem.roles[self.index] = 'defend'
        return self.defense(game_state)
