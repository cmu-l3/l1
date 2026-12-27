import unittest

from math_reward import gpqa_reward_fn, lsat_reward_fn


class MultipleChoiceTest(unittest.TestCase):
    def test_lsat_handles_all_five_options(self):
        for choice in "ABCDE":
            for response in (choice, f"Answer: {choice}.", rf"\boxed{{{choice}}}"):
                for label in "ABCDE":
                    self.assertEqual(lsat_reward_fn(response, label), float(choice == label))

    def test_four_choice_tasks_reject_e(self):
        for label in "ABCD":
            self.assertEqual(gpqa_reward_fn(rf"\boxed{{{label}}}", label), 1.0)
            self.assertEqual(gpqa_reward_fn(rf"Not {label}. \boxed{{E}}", label), 0.0)
        self.assertEqual(gpqa_reward_fn(r"\boxed{E}", "E"), 0.0)

    def test_use_the_final_box(self):
        text = r"I considered \boxed{A}. Final answer: \boxed{E}. Not D."
        self.assertEqual(lsat_reward_fn(text, "A"), 0.0)
        self.assertEqual(lsat_reward_fn(text, "D"), 0.0)
        self.assertEqual(lsat_reward_fn(text, "E"), 1.0)

    def test_do_not_match_letters_inside_words(self):
        for response in ("", "Answer", "Choice", "BAD", r"\boxed{}", r"\boxed{F}"):
            for label in "ABCDE":
                self.assertEqual(lsat_reward_fn(response, label), 0.0)
