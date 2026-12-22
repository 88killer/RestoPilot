"""Frozen budget-2 image restoration from Kaggle 386339888."""

import argparse
import sys
from dataclasses import replace
from hashlib import sha256
from pathlib import Path
from time import perf_counter

import numpy as np

from run_best import dump, load, resolve

BUNDLE = Path(__file__).resolve().parent
sys.path.insert(0, str(BUNDLE / "AgenticIR"))

from region_ir.core import CommandTool, build_regions, execute_region, load_image, save_image
from region_ir.feedback import JointFeedback, Musiq, decide, load_feedback
from region_ir.policy import Ranker, action_features, candidate_tools, prediction_state, state_features

TOOL_CLASS = {"swinir15": 0, "swinir50": 0, "restormer": 1, "fbcnn": 2}
BUDGET = 2
TIME_BUDGET = 300
COST = .025


def entropy(probabilities):
    p = np.clip(probabilities.astype(np.float64), 1e-7, 1 - 1e-7)
    return -(p * np.log2(p) + (1 - p) * np.log2(1 - p))


def admit_both(probabilities, support, proposals, *, cutoffs):
    if not proposals:
        return []
    pixels = probabilities[support]
    mean_p = pixels.mean(axis=0)
    mean_entropy = entropy(pixels).mean(axis=0)
    return [tool for tool in proposals if float(mean_p[TOOL_CLASS[tool]]) >= cutoffs["probability"]
            and float(mean_entropy[TOOL_CLASS[tool]]) <= cutoffs["entropy"]]


class CalibratedRanker(Ranker):
    predicted_compound = False

    def score(self, state, action, no_cost=False, *, inference_cost_weight=None):
        if no_cost or inference_cost_weight != COST:
            raise ValueError("Expected the frozen inference cost weight")
        gain = self.predict(state, action)["gain"]
        value = float(np.sign(gain) * gain * gain)
        if action == "noop":
            return min(value, 0.)
        if self.predicted_compound and action in TOOL_CLASS and value >= -.05:
            return value + .050000000001
        return value


class Guard:
    def __init__(self, feedback, flags):
        self.feedback, self.flags = feedback, flags
        self.original = feedback.config
        self.relaxed = replace(self.original,max_residual_increase=.006)

    @property
    def last(self):
        return self.feedback.last

    def __call__(self, before, after, region):
        accepted, reason = self.feedback(before, after, region)
        values = self.last
        normal_safe = values["normal_change"] <= .001
        residual = decide(values, self.relaxed) and normal_safe
        extra = (self.flags[region.id] and normal_safe
                 and values["color_shift"] <= self.original.max_color_shift
                 and values["quality_gain"] >= 1. and values["residual_gain"] >= -.04)
        return bool(accepted or residual or extra), reason


def event(region,tool,accepted,reason,history,remaining):
    return {"region_id":region.id,"step":sum(item["region_id"] == region.id for item in history),
            "tool_id":tool,"accepted":accepted,"reason":reason,"calls":BUDGET-remaining+1}


def region_context(active):
    # Each region contributes once to the denominators, regardless of tool count.
    highest = {region: max(probabilities.values()) for region, (_, probabilities) in active.items()}
    sum_area = sum(area for area, _ in active.values())
    max_area = max((area for area, _ in active.values()), default=0.)
    sum_severity = sum(area * highest[region] for region, (area, _) in active.items())
    max_prob = max(highest.values(), default=0.)
    context = {}
    for region, (area, probabilities) in active.items():
        for tool, probability in {**probabilities, "stop": highest[region]}.items():
            context[region, tool] = np.asarray(
                [area / sum_area if sum_area else 0., area / max_area if max_area else 0.,
                 area * probability / sum_severity if sum_severity else 0.,
                 probability - max_prob, len(active) / 4.], dtype=np.float32,
            )
    return context


class ContextRanker(CalibratedRanker):
    lambda_c = 1.0

    def predict(self, state, action):
        if action not in self.supported_actions:
            raise ValueError(f"Action absent from ranker training: {action}")
        params = self.params
        x = np.concatenate((action_features(state[:39], action), state[39:], [self.lambda_c]))
        if x.shape != (51,) or x.shape != params["mean"].shape:
            raise ValueError("Expected the 51-dimensional conditioned ranker input")
        x = (x - params["mean"]) / params["scale"]
        hidden = np.maximum(np.einsum("i,ij->j", x, params["w1"]) + params["b1"], 0)
        prediction = np.einsum("i,ij->j", hidden, params["w2"]) + params["b2"]
        gain, cost = float(prediction[0]), max(0., float(prediction[1]))
        return {"gain": gain, "cost": cost, "utility": gain - self.cost_weight * cost}


class FrozenRuntime:
    def __init__(self, lock):
        from region_ir.localizer import Predictor

        cfg = resolve(load(BUNDLE / "config.json"), None)
        options = lock["policy"]
        self.threshold = options["threshold"]
        self.context = options["context"]
        self.max_steps = options["max_region_steps"]
        seed = cfg["seed"]
        self.predictor = Predictor(seed["localizer"], cfg["device"], calibration=seed["calibration"])
        tools_config = resolve(load(BUNDLE / "cloud_tools.json"), None)
        self.tools = {key: CommandTool(**value) for key, value in tools_config.items()}
        original = load_feedback(cfg["feedback_config"])
        self.feedback = JointFeedback(self.predictor, Musiq(cfg["musiq_weights"], cfg["quality_device"]), original)
        self.ranker = ContextRanker(BUNDLE / "frozen/ranker_51d.npz")
        self.ranker.lambda_c = options["lambda_c"]
        self.ranker.require_coverage(self.tools)
        self.ranker.require_perception(self.predictor.provenance, self.threshold)
        self.cutoffs = options["gate"]

    def initialize(self, image):
        prediction = prediction_state(self.predictor,image)
        regions = build_regions(prediction["probabilities"],threshold=self.threshold)
        flags = {r.id: int(np.sum(prediction["probabilities"][r.mask > 0].mean(axis=0) >= .35)) >= 2
                 for r in regions}
        return prediction, regions, Guard(self.feedback,flags)

    def options(self, image, prediction, regions, history, remaining, cutoffs):
        options = []
        for region in regions:
            local = [event["tool_id"] for event in history if event["region_id"] == region.id]
            steps_left = self.max_steps-len(local)
            if steps_left <= 0:
                continue
            proposals = candidate_tools(image,region,prediction,self.tools,self.threshold)
            proposals = [tool for tool in proposals if tool not in local and
                         not (tool.startswith("swinir") and any(t.startswith("swinir") for t in local))]
            admitted = admit_both(prediction["probabilities"],region.mask > 0,proposals,cutoffs=cutoffs)
            state = state_features(image,region,prediction,local,remaining,steps_left)
            options.append((region,state,admitted))
        return options

    def attempt(self, current, region, tool, guard):
        start = perf_counter()
        candidate = execute_region(current,region,self.tools[tool],context=self.context)
        elapsed = perf_counter()-start
        accepted,reason = guard(current.copy(),candidate.copy(),region)
        return candidate if accepted else current, elapsed, accepted, str(reason)

    @staticmethod
    def choose(options, ranker, score_flags):
        active = {region.id: (float(state[9]), {tool: float(state[TOOL_CLASS[tool]]) for tool in tools})
                  for region, state, tools in options if tools}
        context = region_context(active)
        candidates = []
        for region, state, tools in options:
            ranker.predicted_compound = score_flags[region.id]
            for tool in tools:
                augmented = np.concatenate((state, context[region.id, tool]))
                score = ranker.score(augmented, tool, inference_cost_weight=COST)
                if score > 0:
                    candidates.append((score, region, tool))
        chosen = max(candidates, key=lambda item: (item[0], -item[1].id), default=None)
        return (chosen[1], chosen[2]) if chosen is not None else None

    def restore(self, image):
        prediction, regions, guard = self.initialize(image)
        current, history = image, []
        start = perf_counter()
        score_flags = guard.flags
        for remaining in (2, 1):
            if perf_counter() - start >= TIME_BUDGET:
                raise TimeoutError("Frozen route exceeded 300 seconds")
            if remaining == 1:
                prediction = prediction_state(self.predictor, current)
            options = self.options(current, prediction, regions, history, remaining, self.cutoffs)
            if remaining == 1:
                # Feedback keeps the flags from initialization.
                score_flags = {r.id: int(np.sum(state[:3] >= .35)) >= 2 for r, state, _ in options}
            chosen = self.choose(options, self.ranker, score_flags)
            if chosen is None:
                return current, history, "stop"
            region, tool = chosen
            current, seconds, accepted, reason = self.attempt(current, region, tool, guard)
            history.append({**event(region, tool, accepted, reason, history, remaining), "tool_seconds": seconds})
        return current, history, "call_budget"


def check_assets(lock):
    for relative, expected in lock["sha256"].items():
        path = BUNDLE / relative
        checksum = sha256()
        with path.open("rb") as stream:
            for block in iter(lambda: stream.read(1024 * 1024), b""):
                checksum.update(block)
        if checksum.hexdigest() != expected:
            raise ValueError(f"Frozen asset checksum mismatch: {relative}. Restore the branch file and run git lfs pull.")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("input", type=Path, help="Degraded input image")
    parser.add_argument("output", type=Path, help="New output directory")
    args = parser.parse_args()
    if args.output.exists():
        parser.error(f"Output directory already exists: {args.output}")

    import torch

    if not torch.cuda.is_available() or not torch.__version__.startswith("2.7.1"):
        parser.error("Frozen runtime requires CUDA and PyTorch 2.7.1")
    lock = load(BUNDLE / "frozen/manifest.json")
    check_assets(lock)
    image = load_image(args.input)
    runtime = FrozenRuntime(lock)
    started = perf_counter()
    result, history, termination = runtime.restore(image)
    args.output.mkdir(parents=True, exist_ok=False)
    save_image(args.output / "restored.png", result)
    dump(args.output / "trace.json", {
        "version": lock["kaggle_version"],
        "lambda_c": lock["policy"]["lambda_c"],
        "budget": BUDGET,
        "calls": len(history),
        "rejected": sum(not event["accepted"] for event in history),
        "termination": termination,
        "seconds": perf_counter() - started,
        "trace": history,
    })


if __name__ == "__main__":
    main()
