"""P12's tests: the pieces we wrote, checked one by one, then whole scenes in MuJoCo.

    python tests/test_p12.py -v             # from the project folder, about 20 s

Fast tests need no simulator (language, the colour check, the RL environment, the demo's
camera maths). The scene tests run real MuJoCo scenes and check the project's central
claims on one scene each: the verifier refuses an absent ball, the twin does not, the
same scene gives the same answer twice.
"""

from __future__ import annotations

import math
import pathlib
import sys
import unittest

import numpy as np

ROOT = pathlib.Path(__file__).resolve().parent.parent   # the project folder (this file is in tests/)
sys.path[:0] = [str(ROOT), str(ROOT / "scripts")]

import project as P  # noqa: E402
import rl  # noqa: E402


def patch(rgb, size=5, image=64):
    """A 64 x 64 grey picture with a size x size patch of colour rgb (0-1) in the middle, and the middle's uv."""
    img = np.full((image, image, 3), 128, np.uint8)
    c, r = image // 2, size // 2
    img[c - r:c + r + 1, c - r:c + r + 1] = (np.asarray(rgb) * 255).astype(np.uint8)
    return img, np.array([(c + 0.5) / image * 2 - 1, (c + 0.5) / image * 2 - 1])


class Language(unittest.TestCase):
    def test_new_word_is_taught(self):
        self.assertEqual(P.canonical("Look at the SCARLET ball"), "look at the red ball")
        self.assertEqual(P.target_of("look at the scarlet ball", "blue"), "red")

    def test_unknown_word_names_no_ball(self):
        self.assertEqual(P.target_of("look at the crimson ball", "blue"), "blue")   # falls back: nothing named
        self.assertNotIn("crimson", P.SYNONYMS)                                       # deliberately not taught

    def test_new_skill_is_planned(self):
        plan = P.make_plan("look at the red ball, then raise the hand on that side")
        self.assertEqual([s[0] for s in plan], ["look", "raise_side"])

    def test_plain_raise_is_not_the_new_skill(self):
        plan = P.make_plan("look at the red ball, then raise the left hand")
        self.assertEqual(plan[-1][0], "raise")

    def test_say_uses_the_calibrated_threshold(self):
        """project.py --say, demo.py and rl.py all use the threshold the report's run calibrated."""
        self.assertEqual(P.calibrated_threshold(), rl.part1_threshold())


class ColourCheck(unittest.TestCase):
    def test_each_ball_colour_is_read(self):
        from soc4180 import vision
        for name in P.NAMES:
            img, uv = patch(np.asarray(vision.COLOURS[name]) * 0.8)
            self.assertEqual(P.colour_at(img, uv), name)

    def test_shading_does_not_change_the_colour(self):
        """Version 1's bug: dark yellow is nearer green in RGB, but its hue is still yellow."""
        img, uv = patch((0.55, 0.53, 0.09))
        self.assertEqual(P.colour_at(img, uv), "yellow")
        img, uv = patch((0.35, 0.05, 0.05))           # the dark half of a red ball
        self.assertEqual(P.colour_at(img, uv), "red")

    def test_floor_and_sky_are_no_colour(self):
        for grey in ((0.5, 0.5, 0.5), (0.2, 0.25, 0.35), (0.9, 0.9, 0.95), (0.02, 0.02, 0.02)):
            img, uv = patch(grey)
            self.assertEqual(P.colour_at(img, uv), "none", grey)

    def test_counts_are_out_of_25(self):
        img, uv = patch((0.8, 0.1, 0.1))
        counts, bright = P.hue_counts(img, uv)
        self.assertEqual(counts["red"], 25)
        self.assertAlmostEqual(bright, 0.8, delta=0.01)


class RefusalMDP(unittest.TestCase):
    """The reward logic PPO learns from (rl.make_env), on a hand-made episode."""

    def episode(self, correct):
        row = dict(peak=0.9, named=0.6, other=0.0, bright=0.5, az_deg=1.0, correct=int(correct))
        return [dict(row) for _ in range(rl.EXTRA_LOOKS + 1)]

    def env(self, correct, lam=10, variant="evidence"):
        env = rl.make_env({("present", 1, 1.0): self.episode(correct)}, variant, lam, seed=0)
        env.reset()
        return env

    def test_observation_sizes(self):
        self.assertEqual(self.env(True).reset()[0].shape, (6,))
        self.assertEqual(self.env(True, variant="confidence").reset()[0].shape, (3,))

    def test_confidence_agent_cannot_see_the_pixels(self):
        a = rl.observation(dict(peak=0.9, named=1.0, other=0.0, bright=0.5, az_deg=0.0), 0, "confidence")
        b = rl.observation(dict(peak=0.9, named=0.0, other=1.0, bright=0.1, az_deg=0.0), 0, "confidence")
        np.testing.assert_array_equal(a, b)

    def test_rewards(self):
        self.assertEqual(self.env(True).step(rl.DONE)[1:3], (1.0, True))
        self.assertEqual(self.env(False, lam=10).step(rl.DONE)[1:3], (-10.0, True))
        self.assertEqual(self.env(False).step(rl.REFUSE)[1:3], (0.0, True))

    def test_look_costs_and_is_limited(self):
        env = self.env(True)
        for k in range(rl.EXTRA_LOOKS):
            obs, r, done, *_ = env.step(rl.LOOK)
            self.assertEqual((r, done), (-rl.LOOK_COST, False))
            self.assertAlmostEqual(float(obs[-1]), (k + 1) / rl.EXTRA_LOOKS)
        self.assertEqual(env.step(rl.LOOK)[1:3], (-rl.LOOK_COST, True))      # the 4th look ends it

    def test_refusal_threshold_theory(self):
        """DONE pays p - (1 - p) lambda; it beats REFUSE (0) exactly when p > lambda / (1 + lambda)."""
        for lam in rl.LAMBDAS:
            p_star = lam / (1 + lam)
            for p in (p_star - 0.01, p_star + 0.01):
                self.assertEqual(p - (1 - p) * lam > 0, p > p_star)

    def test_confidence_scale_spreads_the_top(self):
        """Version 2's fix: 0.9, 0.99 and 0.999 land far apart, and the order is kept."""
        self.assertAlmostEqual(rl.confidence(0.9), 0.25, places=6)
        self.assertAlmostEqual(rl.confidence(0.99), 0.5, places=6)
        self.assertAlmostEqual(rl.confidence(0.999), 0.75, places=6)
        self.assertLess(rl.confidence(0.5), rl.confidence(0.9))
        self.assertEqual(rl.confidence(1.0), 1.0)                     # capped, not infinite

    def test_baseline_finds_the_threshold_that_separates(self):
        """The simple-rule baseline: on scenes where peak >= 0.95 means correct, it picks a threshold in between."""
        eps = {}
        for i, (peak, correct) in enumerate([(0.99, 1), (0.97, 1), (0.96, 1), (0.9, 0), (0.8, 0), (0.6, 0)]):
            row = dict(peak=peak, named=0.0, other=0.0, bright=0.5, az_deg=0.0, correct=correct)
            eps[("present", i, 1.0)] = [row] * (rl.EXTRA_LOOKS + 1)
        (t, _), reward = rl.fit_rule(eps, "confidence", 10)
        self.assertTrue(0.9 < t <= 0.96, t)
        self.assertAlmostEqual(reward, 0.5)                           # 3 of 6 correct DONEs, no false one

    def test_part1_threshold_is_read_not_typed(self):
        self.assertAlmostEqual(rl.part1_threshold(), 0.663, places=3)


class Stopping(unittest.TestCase):
    """Part 3 (stop.py): the tick-by-tick MDP, its oracle and its sequential rule, on a hand-made episode."""

    def episode(self, first_correct=3, n=None):
        import stop
        n = n or stop.HORIZON + 1
        return [dict(peak=0.9, named=0.6 if t >= first_correct else 0.0, other=0.0, bright=0.5,
                     az_deg=max(0.0, 30.0 - 10.0 * t), correct=int(t >= first_correct)) for t in range(n)]

    def test_look_costs_a_tick_and_time_runs_out(self):
        import stop
        env = stop.make_env({("present", 1, 1.0): self.episode()}, "evidence", 10, seed=0)
        obs, _ = env.reset()
        self.assertEqual(obs.shape, (7,))
        for t in range(stop.HORIZON):
            obs, r, done, *_ = env.step(stop.LOOK)
            self.assertEqual((r, done), (-stop.TICK_COST, False))
        self.assertEqual(env.step(stop.LOOK)[1:3], (-stop.TICK_COST, True))      # out of time: a refusal

    def test_done_too_early_is_wrong(self):
        import stop
        env = stop.make_env({("present", 1, 1.0): self.episode()}, "evidence", 10, seed=0)
        env.reset()
        self.assertEqual(env.step(stop.DONE)[1:3], (-10.0, True))                 # the ball is not centred yet

    def test_observation_sees_the_turn_slowing(self):
        import stop
        ep = self.episode()
        self.assertAlmostEqual(float(stop.observation(ep, 1, "evidence")[5]), 0.5)  # moved 10 deg in 0.1 s
        self.assertEqual(float(stop.observation(ep, 0, "evidence")[5]), 0.0)
        self.assertEqual(stop.observation(ep, 4, "confidence").shape, (4,))

    def test_oracle_stops_at_the_first_correct_tick(self):
        import stop
        self.assertEqual(stop.oracle(self.episode(first_correct=3)), ("DONE", 3))
        self.assertEqual(stop.oracle(self.episode(first_correct=99)), ("REFUSE", 0))

    def test_sequential_rule_waits_for_the_evidence(self):
        import stop
        self.assertEqual(stop.rule_decide("evidence", (0.5, 5, 360, 10), self.episode(first_correct=3)), ("DONE", 3))
        self.assertEqual(stop.rule_decide("evidence", (0.5, 5, 360, 10), self.episode(first_correct=99)), ("REFUSE", 10))


class Statistics(unittest.TestCase):
    """analysis.py: the exact interval and test, against values from the literature."""

    def test_clopper_pearson(self):
        import analysis
        lo, hi = analysis.clopper_pearson(0, 100)
        self.assertEqual(lo, 0.0)
        self.assertAlmostEqual(hi, 0.0362, places=4)                  # the "rule of three", exactly: 3.62 %
        lo, hi = analysis.clopper_pearson(36, 100)
        self.assertAlmostEqual(lo, 0.2664, places=3)
        self.assertAlmostEqual(hi, 0.4624, places=3)

    def test_fisher_exact(self):
        import analysis
        self.assertAlmostEqual(analysis.fisher_exact(1, 4, 3, 4), 0.4857, places=4)   # the lady tasting tea, 2 x 2
        self.assertAlmostEqual(analysis.fisher_exact(0, 10, 0, 10), 1.0)

    def test_logistic_recovers_a_known_rule(self):
        import analysis
        rng = np.random.default_rng(0)
        x = rng.uniform(-3, 3, 4000)
        y = (rng.uniform(size=x.size) < 1 / (1 + np.exp(-2 * x))).astype(float)
        w = analysis.fit_logistic(np.stack([x, np.ones_like(x)], 1), y)
        self.assertAlmostEqual(w[0], 2.0, delta=0.2)
        self.assertAlmostEqual(w[1], 0.0, delta=0.15)

    def test_aurc_does_not_depend_on_the_order_of_ties(self):
        """Equal scores cannot be ranked by the score: the area must be the same in any row order."""
        import analysis
        y = np.array([1, 1, 0, 0], float)
        self.assertAlmostEqual(analysis.aurc(np.ones(4), y)[2], 0.5)
        self.assertAlmostEqual(analysis.aurc(np.ones(4), y[::-1])[2], 0.5)
        self.assertAlmostEqual(analysis.aurc(np.array([3.0, 2, 1, 0]), y)[2], (0 + 0 + 1 / 3 + 1 / 2) / 4)


class DemoCamera(unittest.TestCase):
    def test_lookat_projects_to_the_centre(self):
        import demo
        x, y = demo.project_point(np.array(demo.CAMERA["lookat"]), 1280, 720)
        self.assertAlmostEqual(x, 640, delta=1e-6)
        self.assertAlmostEqual(y, 360, delta=1e-6)

    def test_up_is_up(self):
        import demo
        _, y_low = demo.project_point(np.array(demo.CAMERA["lookat"]), 1280, 720)
        _, y_high = demo.project_point(np.array(demo.CAMERA["lookat"]) + [0, 0, 0.5], 1280, 720)
        self.assertLess(y_high, y_low)

    def test_light_command_never_crashes(self):
        import demo
        self.assertEqual(demo.light_level("0.3"), 0.3)
        self.assertEqual(demo.light_level(".5"), 0.5)
        for bad in ("1.2.3", ".", "", "5", "0", "-1", "dark"):
            self.assertIsNone(demo.light_level(bad), bad)


class Scenes(unittest.TestCase):
    """Real MuJoCo scenes (seed 3, the demo's scene): the project's claims, one scene each."""

    @classmethod
    def setUpClass(cls):
        import torch
        from soc4180 import agent
        torch.set_num_threads(4)
        cls.body = agent.Body()
        cls.eyes = agent.Eyes(cls.body, P.CHECKPOINT)

    def run_(self, cond, who, seed=3):
        return P.run_scene(self.body, self.eyes, cond, seed, who, threshold=0.663)

    def test_verifier_refuses_an_absent_ball(self):
        r = self.run_("two_step_absent", "verify")
        self.assertEqual((r["done"], r["hand"]), (0, ""))

    def test_twin_raises_a_hand_for_an_absent_ball(self):
        r = self.run_("two_step_absent", "twin")
        self.assertEqual(r["done"], 1)
        self.assertEqual(r["false_done"], 1)
        self.assertIn(r["hand"], ("left", "right"))

    def test_verifier_raises_the_correct_hand(self):
        r = self.run_("two_step", "verify")
        self.assertEqual((r["done"], r["correct"], r["correct_hand"]), (1, 1, 1))

    def test_twin_and_verifier_make_the_same_movement(self):
        a, b = self.run_("absent", "verify"), self.run_("absent", "twin")
        self.assertEqual(a["true_err_deg"], b["true_err_deg"])
        self.assertEqual(a["net_az_deg"], b["net_az_deg"])

    def test_same_scene_same_answer(self):
        self.assertEqual(self.run_("present", "verify"), self.run_("present", "verify"))

    def test_unknown_word_is_refused_by_every_agent(self):
        for who in P.AGENTS:
            r = self.run_("unknown_word", who)
            self.assertEqual(r["done"], 0, who)
            self.assertTrue(math.isnan(r["true_err_deg"]))      # refused before any turn

    def test_learned_agent_refuses_an_absent_ball(self):
        policy, variant = rl.load_chosen()
        r = rl.rl_scene(self.body, self.eyes, policy, variant, "two_step_absent", 3)
        self.assertEqual((r["done"], r["hand"]), (0, ""))

    def test_course_skill_still_works(self):
        """'raise the left hand' names no ball: the course's own skill does it and checks the hand height."""
        r = P.run_scene(self.body, self.eyes, "present", 3, "verify", instruction="raise the left hand")
        self.assertEqual((r["plan"], r["done"], r["correct"], r["false_done"]), ("raise", 1, 1, 0))
        self.assertIn("left hand at", r["said"])

    def test_that_side_needs_a_look_first(self):
        r = P.run_scene(self.body, self.eyes, "present", 3, "verify", instruction="raise the hand on that side")
        self.assertEqual((r["done"], r["hand"]), (0, ""))
        self.assertFalse(self.body.frames)                      # refused before moving

    def test_no_skill_is_refused_by_name(self):
        r = P.run_scene(self.body, self.eyes, "present", 3, "verify", instruction="dance")
        self.assertEqual((r["done"], r["said"]), (0, 'refused: no skill for "dance"'))


class DemoCaptions(unittest.TestCase):
    """demo.py says what really happened: each verdict and its colour, checked against the result row."""

    @classmethod
    def setUpClass(cls):
        import demo
        cls.demo = demo
        cls.rec = demo.Recorder(Scenes.body, Scenes.eyes) if hasattr(Scenes, "body") else None
        if cls.rec is None:
            import torch
            from soc4180 import agent
            torch.set_num_threads(4)
            body = agent.Body()
            cls.rec = demo.Recorder(body, agent.Eyes(body, P.CHECKPOINT))
        cls.dt = 17 * cls.rec.body.model.opt.timestep

    def end(self, clip):
        return self.demo.captions(clip, len(clip["frames"]) + 5, self.dt)

    def test_the_four_demo_clips(self):
        expected = [("REFUSED: correct", "good"), ("WRONG: a hand raised", "bad"), ("CORRECT: the right hand", "good"),
                    ("REFUSED: correct", "good")]
        for clip, (start, tone) in zip(self.rec.demo(), expected):
            cap = self.end(clip)
            self.assertTrue(cap["verdict"].startswith(start), cap["verdict"])
            self.assertEqual(cap["tone"], tone)
            self.assertEqual(cap["accepted"], bool(clip["row"]["done"]))

    def test_unknown_word_names_no_ball(self):
        clip = self.rec.clip("verify", "look at the crimson ball")
        cap = self.end(clip)
        self.assertFalse(clip["named"])
        self.assertFalse(clip["moved"])
        self.assertIn("does not know", cap["verdict"])
        self.assertIn("No ball has that name", cap["truth"])

    def test_captions_turn_while_turning(self):
        clip = self.rec.clip("verify", "look at the red ball")
        self.assertTrue(self.demo.captions(clip, 0, self.dt)["turning"])
        self.assertEqual(self.demo.captions(clip, 0, self.dt)["verdict"], "")

    def test_course_skill_has_its_own_captions(self):
        """No ball in the words: no 'turning' caption, no gaze ray or cross, the hand's own check as the verdict."""
        clip = self.rec.clip("verify", "raise the left hand")
        self.assertFalse(self.demo.captions(clip, 0, self.dt)["turning"])
        cap = self.end(clip)
        self.assertTrue(cap["verdict"].startswith("DONE"), cap["verdict"])
        self.assertEqual(cap["tone"], "good")
        self.assertIsNone(self.demo.cross_colour(cap))
        cap = self.end(self.rec.clip("verify", "dance"))
        self.assertIn("no skill", cap["verdict"])

    def test_the_last_frame_always_shows_the_verdict(self):
        for words in ("look at the red ball", "look at the red ball, then raise the hand on that side"):
            clip = self.rec.clip("verify", words)
            cap = self.demo.captions(clip, len(clip["frames"]) - 1, self.dt)
            self.assertFalse(cap["turning"], words)
            self.assertNotEqual(cap["verdict"], "", words)


if __name__ == "__main__":
    unittest.main()
