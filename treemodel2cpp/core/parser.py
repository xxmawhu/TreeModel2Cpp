from __future__ import annotations

import json
import math
import re
import struct
from typing import TYPE_CHECKING, Any

from loguru import logger

from .model_utils import ModelType, detect_model_type
from .tree import TreeData

if TYPE_CHECKING:
    pass


def _to_float32(value: float) -> float:
    """Snap a model split threshold to its IEEE-754 float32 value.

    XGBoost and CatBoost train and compare in float32; their text/JSON dumps
    print decimal approximations of the float32 threshold. Snapping here keeps
    generated C++ comparisons identical to the library even when the decimal
    dump rounds past the exact float32 value.
    """
    return struct.unpack("!f", struct.pack("!f", float(value)))[0]


class ModelParser:
    def __init__(self) -> None:
        self.base_score: float = 0.0
        self.model_type: ModelType | None = None

    def parse(self, model: Any) -> list[TreeData]:
        detected = detect_model_type(model)
        self.base_score = 0.0
        self.model_type = detected

        if detected == ModelType.LIGHTGBM:
            return self._parse_lightgbm(model)

        if detected == ModelType.XGBOOST:
            return self._parse_xgboost(model)

        return self._parse_catboost(model)

    @logger.catch(reraise=True)
    def _parse_lightgbm(self, booster: Any) -> list[TreeData]:
        logger.info("Parsing LightGBM Booster object")
        model_str = booster.model_to_string()
        return self._parse_lightgbm_string(model_str)

    def _parse_lightgbm_string(self, model_str: str) -> list[TreeData]:
        trees: list[TreeData] = []
        current_tree_data: dict[str, list | int | bool] = {}

        for line in model_str.splitlines():
            line = line.rstrip("\n")

            if line.startswith("num_class="):
                num_class = int(line.split("=")[1])
                if num_class > 1:
                    raise ValueError(
                        f"LightGBM multiclass model (num_class={num_class}) is not "
                        "supported: treemodel2cpp generates a scalar predictor that "
                        "supports regression and binary models only."
                    )

            elif line.startswith("objective=multiclass"):
                raise ValueError(
                    "LightGBM multiclass objective is not supported: "
                    "treemodel2cpp generates a scalar predictor for regression/binary."
                )

            elif line.startswith("is_linear=") and int(line.split("=")[1]) != 0:
                raise ValueError(
                    "LightGBM linear_tree models are not supported: linear leaf "
                    "coefficients (leaf_coeff/leaf_const) are not represented by the "
                    "generated tree predictor."
                )

            elif line.startswith("Tree="):
                if current_tree_data:
                    trees.append(self._create_tree(current_tree_data))
                current_tree_data = {"tree_id": int(line.split("=")[1])}

            elif line.startswith("num_leaves="):
                current_tree_data["num_leaves"] = int(line.split("=")[1])

            elif line.startswith("split_feature="):
                current_tree_data["split_feature"] = [
                    int(x) for x in line.split("=")[1].split()
                ]

            elif line.startswith("threshold="):
                current_tree_data["threshold"] = [
                    float(x) for x in line.split("=")[1].split()
                ]

            elif line.startswith("decision_type="):
                current_tree_data["decision_type"] = [
                    int(x) for x in line.split("=")[1].split()
                ]

            elif line.startswith("cat_boundaries="):
                # Non-empty categorical split metadata in model string.
                raw = line.split("=", 1)[1].strip()
                if raw:
                    current_tree_data["has_categorical"] = True

            elif line.startswith("left_child="):
                current_tree_data["left_child"] = [
                    int(x) for x in line.split("=")[1].split()
                ]

            elif line.startswith("right_child="):
                current_tree_data["right_child"] = [
                    int(x) for x in line.split("=")[1].split()
                ]

            elif line.startswith("leaf_value="):
                current_tree_data["leaf_value"] = [
                    float(x) for x in line.split("=")[1].split()
                ]

        if current_tree_data:
            trees.append(self._create_tree(current_tree_data))

        logger.info(f"Parsed {len(trees)} trees from model")
        return trees

    def _create_tree(self, data: dict) -> TreeData:
        decision_types = data.get("decision_type", [])
        if data.get("has_categorical"):
            raise ValueError(
                "LightGBM categorical split models are not supported: categorical "
                "decision_type/cat_boundaries splits require category routing that "
                "the generated numeric predictor does not implement."
            )
        missing_left: list[bool | None] = []
        for dt in decision_types:
            if dt & 1:
                raise ValueError(
                    "LightGBM categorical split models are not supported: "
                    "decision_type has the categorical bit set."
                )
            missing_type = (dt >> 2) & 3
            default_left = bool((dt >> 1) & 1)
            if missing_type != 0:
                missing_left.append(default_left)
            else:
                missing_left.append(None)
        return TreeData(
            tree_id=data.get("tree_id", 0),
            num_leaves=data["num_leaves"],
            split_feature=data.get("split_feature", []),
            threshold=data.get("threshold", []),
            left_child=data.get("left_child", []),
            right_child=data.get("right_child", []),
            leaf_value=data.get("leaf_value", []),
            use_strict_lt=self.model_type != ModelType.LIGHTGBM,
            missing_left=missing_left,
        )

    @staticmethod
    def _parse_xgboost_base_score(raw_value: Any) -> float:
        """Parse base_score from XGBoost save_config().

        XGBoost <= 3.0 stores a scalar string such as ``"5E-1"``.
        XGBoost >= 3.1 stores a JSON array string such as ``"[5E-1]"``.
        Multi-target models store multiple values and are not supported by
        the scalar generated predictor; reject them explicitly.
        """
        value = raw_value
        if isinstance(value, str):
            value = json.loads(value)

        if isinstance(value, list):
            if len(value) != 1:
                raise ValueError(
                    f"XGBoost multi-target base_score is not supported: {raw_value!r}"
                )
            value = value[0]

        if isinstance(value, bool) or not isinstance(value, (int, float)):
            raise ValueError(f"Unsupported XGBoost base_score: {raw_value!r}")
        return float(value)

    @staticmethod
    def _xgboost_base_score_to_margin(base_score: float, objective: str) -> float:
        """Convert XGBoost config base_score (prediction space) to margin space.

        XGBoost stores base_score in the objective's prediction space and
        boosts trees in margin space: logistic objectives use logit, log-link
        objectives use log. Generated predictors add tree leaves to the margin
        base score, so the transform must be applied here.
        """
        if objective in ("binary:logistic", "reg:logistic"):
            if not 0.0 < base_score < 1.0:
                raise ValueError(
                    f"XGBoost {objective} base_score must be in (0, 1), "
                    f"got {base_score}"
                )
            return math.log(base_score / (1.0 - base_score))
        if objective in ("count:poisson", "reg:gamma", "reg:tweedie"):
            if base_score <= 0.0:
                raise ValueError(
                    f"XGBoost {objective} base_score must be positive, got {base_score}"
                )
            return math.log(base_score)
        return base_score

    @logger.catch(reraise=True)
    def _parse_xgboost(self, booster: Any) -> list[TreeData]:
        """Parse XGBoost Booster, with fallback for old versions (< 1.0).

        Strategy:
            1. Try JSON dump via ``get_dump(dump_format="json")`` (XGBoost >= 1.0)
            2. Fallback to text dump via ``get_dump()`` (XGBoost >= 0.72)
        """
        logger.info("Parsing XGBoost Booster object")

        # Try to get base_score and num_trees from save_config (XGBoost >= 1.0)
        num_trees = 0
        try:
            config = json.loads(booster.save_config())
            gb = config["learner"]["gradient_booster"]
            if "gbtree_model_param" in gb:
                num_trees = int(gb["gbtree_model_param"]["num_trees"])
            elif "model" in gb:
                num_trees = int(gb["model"]["num_trees"])

            base_score_raw = config["learner"]["learner_model_param"].get(
                "base_score", "0"
            )
            objective = config["learner"].get("objective", {}).get("name", "")
            model_param = config["learner"]["learner_model_param"]
            num_class = int(model_param.get("num_class", 1))
            num_target = int(model_param.get("num_target", 1))
            if num_class > 1 or num_target > 1:
                raise ValueError(
                    "XGBoost multiclass/multi-target models are not supported: "
                    f"num_class={num_class}, num_target={num_target}; the generated "
                    "predictor returns a single scalar margin."
                )
            parsed_base_score = self._parse_xgboost_base_score(base_score_raw)
            self.base_score = self._xgboost_base_score_to_margin(
                parsed_base_score, objective
            )
            logger.info(
                "XGBoost base_score = {} (objective={}, raw={})",
                self.base_score,
                objective,
                parsed_base_score,
            )
        except (AttributeError, TypeError) as e:
            logger.debug(f"save_config() not available (XGBoost < 1.0?): {e}")
            # XGBoost < 1.0 defaults base_score to 0.5 (for all objectives)
            self.base_score = 0.5
            logger.info(f"XGBoost base_score = {self.base_score} (default for < 1.0)")

        # Try JSON dump first (XGBoost >= 1.0)
        try:
            tree_dumps = booster.get_dump(dump_format="json")
            if not num_trees:
                num_trees = len(tree_dumps)

            trees = []
            for i in range(num_trees):
                tree_data = json.loads(tree_dumps[i])
                trees.append(self._parse_xgboost_tree(tree_data, i))
            logger.info(f"Parsed {len(trees)} trees from XGBoost model (JSON dump)")
            return trees
        except (TypeError, ValueError) as e:
            logger.debug(
                f"get_dump(dump_format='json') failed, falling back to text dump: {e}"
            )

        # Fallback: text dump (XGBoost >= 0.72)
        return self._parse_xgboost_text(booster, num_trees)

    def _parse_xgboost_text(self, booster: Any, num_trees: int) -> list[TreeData]:
        """Parse XGBoost model using text dump (XGBoost >= 0.72 compatibility).

        Text dump format per tree:
            node_id:[f<feature_id><threshold] yes=Y,no=N,missing=M
            \tleaf=value
        """
        tree_dumps = booster.get_dump()
        if not num_trees:
            num_trees = len(tree_dumps)

        trees = []
        for i in range(num_trees):
            tree_text = tree_dumps[i]
            tree_data = self._parse_xgboost_text_tree(tree_text)
            trees.append(tree_data)
        logger.info(f"Parsed {len(trees)} trees from XGBoost model (text dump)")
        return trees

    @staticmethod
    def _parse_xgboost_text_tree(tree_text: str) -> TreeData:
        """Parse a single XGBoost tree from text dump format.

        Each line is either:
            node_id:[f<feature_id><threshold] yes=Y,no=N,missing=M
        or:
            node_id:leaf=<value>
        with indentation indicating depth.
        """
        # Build node map: orig_id -> {split, threshold, yes, no, leaf}
        node_map: dict[int, dict] = {}
        split_pattern = re.compile(
            r"^(\d+):\[f(\d+)<(-?[\d.eE+-]+)\]\s+yes=(\d+),no=(\d+)(?:,missing=(\d+))?"
        )
        leaf_pattern = re.compile(r"^(\d+):leaf=(-?[\d.eE+-]+)")

        for line in tree_text.strip().splitlines():
            line = line.strip()
            if not line:
                continue

            m = split_pattern.match(line)
            if m:
                node_id = int(m.group(1))
                yes_id = int(m.group(4))
                no_id = int(m.group(5))
                missing_id = int(m.group(6)) if m.group(6) is not None else no_id
                node_map[node_id] = {
                    "is_leaf": False,
                    "split": int(m.group(2)),
                    "threshold": _to_float32(float(m.group(3))),
                    "yes": yes_id,
                    "no": no_id,
                    "missing": missing_id,
                    "missing_left": missing_id == yes_id,
                }
                continue

            m = leaf_pattern.match(line)
            if m:
                node_id = int(m.group(1))
                node_map[node_id] = {
                    "is_leaf": True,
                    "leaf_value": float(m.group(2)),
                }

        if not node_map:
            raise ValueError("Empty XGBoost text dump: no nodes found")

        # Find root (node 0)
        root = node_map.get(0)
        if root is None:
            raise ValueError("XGBoost text dump: root node 0 not found")

        # Rebuild tree structure in DFS order (matching JSON parser traverse())
        nodes: list[dict] = []
        node_id_map: dict[int, int] = {}
        counter = [0]

        def traverse(orig_id: int) -> None:
            if orig_id not in node_map:
                return

            new_id = counter[0]
            counter[0] += 1
            node_id_map[orig_id] = new_id

            node = node_map[orig_id]
            if node["is_leaf"]:
                nodes.append(
                    {
                        "new_id": new_id,
                        "is_leaf": True,
                        "leaf_value": node["leaf_value"],
                    }
                )
            else:
                nodes.append(
                    {
                        "new_id": new_id,
                        "is_leaf": False,
                        "split_feature": node["split"],
                        "threshold": node["threshold"],
                        "left_child": node["yes"],
                        "right_child": node["no"],
                        "missing_left": node["missing_left"],
                    }
                )
                traverse(node["yes"])
                traverse(node["no"])

        traverse(0)

        # Separate leaves and internals (same logic as _parse_xgboost_tree)
        leaves = sorted(
            [n for n in nodes if n.get("is_leaf")], key=lambda n: n["new_id"]
        )
        internals = sorted(
            [n for n in nodes if not n.get("is_leaf")], key=lambda n: n["new_id"]
        )

        num_internal = len(internals)
        num_leaves = len(leaves)

        split_feature = [0] * num_internal
        threshold = [0.0] * num_internal
        left_child = [-1] * num_internal
        right_child = [-1] * num_internal
        leaf_value = [0.0] * num_leaves
        missing_left: list[bool | None] = [None] * num_internal

        internal_id_map: dict[int, int] = {}
        for idx, node in enumerate(internals):
            internal_id_map[node["new_id"]] = idx

        leaf_id_map: dict[int, int] = {}
        for idx, node in enumerate(leaves):
            leaf_id_map[node["new_id"]] = -(idx + 1)
            leaf_value[idx] = float(node["leaf_value"])

        has_left_routing = any(node.get("missing_left") for node in internals)
        for node in internals:
            idx = internal_id_map[node["new_id"]]
            split_feature[idx] = node["split_feature"]
            threshold[idx] = node["threshold"]
            if has_left_routing:
                missing_left[idx] = bool(node.get("missing_left"))

            left_orig = node["left_child"]
            right_orig = node["right_child"]

            if left_orig in internal_id_map:
                left_child[idx] = internal_id_map[left_orig]
            else:
                left_child[idx] = leaf_id_map[left_orig]

            if right_orig in internal_id_map:
                right_child[idx] = internal_id_map[right_orig]
            else:
                right_child[idx] = leaf_id_map[right_orig]

        return TreeData(
            tree_id=0,
            num_leaves=num_leaves,
            split_feature=split_feature,
            threshold=threshold,
            left_child=left_child,
            right_child=right_child,
            leaf_value=leaf_value,
            use_strict_lt=True,  # XGBoost uses strict less-than
            missing_left=missing_left,
        )

    def _parse_xgboost_tree(self, tree_data: dict, tree_id: int) -> TreeData:
        nodes: list[dict] = []
        node_id_map: dict[int, int] = {}
        counter = [0]

        def traverse(node: dict) -> int:
            """Pre-order traversal: append current node BEFORE recursing children.

            Critical: Root node must get new_id=0, so that internals[0] is the root
            after sorting. Post-order traversal (append AFTER recursing) breaks this.
            """
            orig_id = node["nodeid"]
            new_id = counter[0]
            counter[0] += 1
            node_id_map[orig_id] = new_id

            if "leaf" in node:
                nodes.append(
                    {
                        "new_id": new_id,
                        "is_leaf": True,
                        "leaf_value": node["leaf"],
                    }
                )
            else:
                left_orig = node["yes"]
                right_orig = node["no"]

                children_map = {c["nodeid"]: c for c in node["children"]}
                left_child_node = children_map[left_orig]
                right_child_node = children_map[right_orig]

                # Pre-order: append internal node BEFORE recursing
                # Use orig_id for children, will remap later
                nodes.append(
                    {
                        "new_id": new_id,
                        "is_leaf": False,
                        "split_feature": (
                            int(node["split"])
                            if isinstance(node["split"], int)
                            else int(node["split"].replace("f", ""))
                        ),
                        "threshold": _to_float32(node["split_condition"]),
                        "left_child_orig": left_orig,
                        "right_child_orig": right_orig,
                        "missing_left": node.get("missing") == left_orig,
                    }
                )

                # Then recurse children
                traverse(left_child_node)
                traverse(right_child_node)

            return new_id

        traverse(tree_data)

        leaves = sorted(
            [n for n in nodes if n.get("is_leaf")], key=lambda n: n["new_id"]
        )
        internals = sorted(
            [n for n in nodes if not n.get("is_leaf")], key=lambda n: n["new_id"]
        )

        num_internal = len(internals)
        num_leaves = len(leaves)

        split_feature = [0] * num_internal
        threshold = [0.0] * num_internal
        left_child = [-1] * num_internal
        right_child = [-1] * num_internal
        leaf_value = [0.0] * num_leaves
        missing_left: list[bool | None] = [None] * num_internal

        internal_id_map = {}
        for i, node in enumerate(internals):
            internal_id_map[node["new_id"]] = i

        leaf_id_map = {}
        for i, node in enumerate(leaves):
            leaf_id_map[node["new_id"]] = -(i + 1)
            leaf_value[i] = float(node["leaf_value"])

        has_left_routing = any(node.get("missing_left") for node in internals)
        for node in internals:
            idx = internal_id_map[node["new_id"]]
            split_feature[idx] = node["split_feature"]
            threshold[idx] = node["threshold"]
            if has_left_routing:
                missing_left[idx] = bool(node.get("missing_left"))

            # Step 1: Convert orig child IDs to new IDs via node_id_map
            # Step 2: Convert new IDs to internal_idx or leaf_idx
            left_orig = node["left_child_orig"]
            right_orig = node["right_child_orig"]

            left_new = node_id_map[left_orig]
            right_new = node_id_map[right_orig]

            if left_new in internal_id_map:
                left_child[idx] = internal_id_map[left_new]
            else:
                left_child[idx] = leaf_id_map[left_new]

            if right_new in internal_id_map:
                right_child[idx] = internal_id_map[right_new]
            else:
                right_child[idx] = leaf_id_map[right_new]

        return TreeData(
            tree_id=tree_id,
            num_leaves=num_leaves,
            split_feature=split_feature,
            threshold=threshold,
            left_child=left_child,
            right_child=right_child,
            leaf_value=leaf_value,
            use_strict_lt=True,  # XGBoost uses strict less-than
            missing_left=missing_left,
        )

    @logger.catch(reraise=True)
    def _parse_catboost(self, model: Any) -> list[TreeData]:
        logger.info("Parsing CatBoost model object")
        import tempfile

        from pathlib import Path as _Path

        with tempfile.NamedTemporaryFile(
            mode="w", suffix=".json", delete=False, dir=_Path.cwd()
        ) as f:
            temp_path = f.name

        try:
            model.save_model(temp_path, format="json")
            import json

            with open(temp_path, encoding="utf-8") as f:
                model_json = json.load(f)

            features_info = model_json.get("features_info", {})
            if features_info.get("categorical_features"):
                raise ValueError(
                    "CatBoost categorical features are not supported: "
                    "one-hot/CTR categorical splits are not implemented by the "
                    "generated numeric predictor."
                )
            float_features = features_info.get("float_features", [])
            nan_treatments: dict[int, str] = {}
            has_nans_map: dict[int, bool] = {}
            for idx, feat in enumerate(float_features):
                nan_treatments[idx] = str(feat.get("nan_value_treatment", "AsFalse"))
                has_nans_map[idx] = bool(feat.get("has_nans", False))
            oblivious_trees = model_json.get("oblivious_trees", [])
            if not oblivious_trees:
                if model_json.get("trees"):
                    raise ValueError(
                        "CatBoost non-oblivious grow_policy (Lossguide/Depthwise) is "
                        "not supported: only symmetric oblivious_trees are supported."
                    )
            trees = []
            for i, tree_data in enumerate(oblivious_trees):
                for split in tree_data.get("splits", []):
                    split_type = split.get("split_type", "FloatFeature")
                    if split_type != "FloatFeature":
                        raise ValueError(
                            f"CatBoost split_type={split_type!r} (categorical/CTR) "
                            "is not supported; only numeric FloatFeature splits are "
                            "implemented."
                        )
                trees.append(
                    self._parse_catboost_tree(
                        tree_data, i, nan_treatments, has_nans_map
                    )
                )

            # Extract scale and bias from scale_and_bias
            # Format: [scale, [bias]] or [scale, bias]
            scale = 1.0
            scale_and_bias = model_json.get("scale_and_bias", [1, [0]])
            if isinstance(scale_and_bias, list) and len(scale_and_bias) >= 2:
                if scale_and_bias[0] is not None:
                    scale = float(scale_and_bias[0])
                bias = scale_and_bias[1]
                if isinstance(bias, list):
                    self.base_score = float(bias[0]) if bias else 0.0
                else:
                    self.base_score = float(bias)
            if scale != 1.0:
                for tree in trees:
                    tree.leaf_value = [v * scale for v in tree.leaf_value]
            logger.info(f"CatBoost base_score = {self.base_score}, scale = {scale}")

            logger.info(f"Parsed {len(trees)} trees from CatBoost model")
            return trees
        finally:
            from pathlib import Path

            Path(temp_path).unlink(missing_ok=True)

    def _parse_catboost_tree(
        self,
        tree_data: dict,
        tree_id: int,
        nan_treatments: dict[int, str] | None = None,
        has_nans_map: dict[int, bool] | None = None,
    ) -> TreeData:
        """Parse CatBoost oblivious tree into full binary tree representation.

        CatBoost stores oblivious trees compactly: one split per depth level,
        with 2^depth leaf values. We expand this to a full binary tree where
        every internal node at depth d uses the d-th split's feature/threshold.
        """
        splits = tree_data.get("splits", [])
        leaf_values = tree_data.get("leaf_values", [])

        depth = len(splits)
        expected_leaves = 1 << depth
        if len(leaf_values) != expected_leaves:
            if len(leaf_values) % expected_leaves == 0:
                raise ValueError(
                    "CatBoost multiclass/multi-output models are not supported: "
                    f"tree {tree_id} has {len(leaf_values)} leaf values for depth "
                    f"{depth} (expected {expected_leaves} scalar leaves)."
                )
            raise ValueError(
                f"CatBoost tree {tree_id} has {len(leaf_values)} leaf values for "
                f"depth {depth} (expected {expected_leaves})."
            )
        num_leaves = len(leaf_values)

        if depth == 0:
            # Single-leaf tree (stump)
            return TreeData(
                tree_id=tree_id,
                num_leaves=1,
                split_feature=[],
                threshold=[],
                left_child=[],
                right_child=[],
                leaf_value=leaf_values[:1],
                use_strict_lt=True,
            )

        # Expand oblivious tree to full binary tree
        # Internal nodes: 0..n_internal-1 in level-order (heap index)
        n_internal = (1 << depth) - 1

        split_feature = [0] * n_internal
        threshold = [0.0] * n_internal
        left_child = [-1] * n_internal
        right_child = [-1] * n_internal

        # Extract per-level split info
        level_feat = []
        level_th = []
        level_missing_left: list[bool | None] = []
        nan_treatments = nan_treatments or {}
        has_nans_map = has_nans_map or {}
        for split in splits:
            # CatBoost JSON uses 'float_feature_index' (not 'split_feature_index')
            feat_idx = split.get(
                "float_feature_index",
                split.get("split_feature_index", 0),
            )
            level_feat.append(feat_idx)
            level_th.append(_to_float32(split.get("border", 0.0)))
            if has_nans_map.get(feat_idx, False):
                treatment = nan_treatments.get(feat_idx, "AsFalse")
                if treatment in ("AsFalse", "AsIs"):
                    level_missing_left.append(True)
                elif treatment == "AsTrue":
                    level_missing_left.append(False)
                else:
                    raise ValueError(
                        f"CatBoost nan_value_treatment={treatment!r} on float "
                        f"feature {feat_idx} is not supported."
                    )
            else:
                level_missing_left.append(None)

        # Fill internal nodes: node at heap index i has depth = floor(log2(i+1))
        # Nodes at depth d: indices [2^d - 1, 2^(d+1) - 2]
        missing_left: list[bool | None] = [None] * n_internal
        for d in range(depth):
            start = (1 << d) - 1
            end = (1 << (d + 1)) - 1
            for idx in range(start, end):
                split_feature[idx] = level_feat[d]
                threshold[idx] = level_th[d]
                missing_left[idx] = level_missing_left[d]
                left_child[idx] = 2 * idx + 1
                right_child[idx] = 2 * idx + 2

        # Convert leaf indices: the last `num_leaves` nodes are leaves
        # Leaf heap indices: [n_internal, n_internal + num_leaves - 1]
        # Map to negative indices: -(leaf_pos + 1)
        # But we only need to fix the children of the last internal level
        last_level_start = (1 << (depth - 1)) - 1
        last_level_end = (1 << depth) - 1
        for idx in range(last_level_start, last_level_end):
            left_heap = 2 * idx + 1
            right_heap = 2 * idx + 2
            # Convert heap index to leaf position
            left_leaf_pos = left_heap - n_internal
            right_leaf_pos = right_heap - n_internal
            left_child[idx] = -(left_leaf_pos + 1)
            right_child[idx] = -(right_leaf_pos + 1)

        # Reorder leaf values from CatBoost bit-indexed to heap-indexed.
        # CatBoost: leaf_values[bits] where bit d = (fv >= border at depth d).
        # Heap tree: leaf position determined by traversing left/right decisions.
        n_leaves = len(leaf_values)
        reordered_leaves = [0.0] * n_leaves
        for bits in range(n_leaves):
            node = 0
            for d in range(depth):
                go_right = (bits >> d) & 1
                node = 2 * node + (2 if go_right else 1)
            heap_pos = node - n_internal
            reordered_leaves[heap_pos] = float(leaf_values[bits])

        return TreeData(
            tree_id=tree_id,
            num_leaves=num_leaves,
            split_feature=split_feature,
            threshold=threshold,
            left_child=left_child,
            right_child=right_child,
            leaf_value=reordered_leaves,
            use_strict_lt=False,  # CatBoost goes left when feature <= border
            missing_left=missing_left,
        )
