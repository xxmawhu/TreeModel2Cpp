from __future__ import annotations

import sys
import tempfile
from pathlib import Path

_PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(_PROJECT_ROOT))
_TMP_DIR = Path(__file__).resolve().parent / ".tmp-pytest"
_TMP_DIR.mkdir(parents=True, exist_ok=True)
tempfile.tempdir = str(_TMP_DIR)

import lightgbm as lgb
import numpy as np
import pytest
from packaging.version import Version

from treemodel2cpp import (
    CGenerator,
    CPPGenerator,
    ModelParser,
    TreeData,
    gen_header,
    get_oblivious_k_values,
)


def create_test_model(num_trees: int = 5, num_features: int = 10) -> lgb.Booster:
    np.random.seed(42)
    X = np.random.randn(100, num_features)
    y = np.random.randn(100)
    train_data = lgb.Dataset(X, label=y)
    params = {
        "objective": "regression",
        "num_leaves": 8,
        "verbose": -1,
        "num_threads": 1,
    }
    return lgb.train(params, train_data, num_boost_round=num_trees)


class TestTreeData:
    def test_create_tree_data(self) -> None:
        tree = TreeData(
            tree_id=0,
            num_leaves=3,
            split_feature=[0, 1],
            threshold=[0.5, 0.3],
            left_child=[-1, -2],
            right_child=[1, -3],
            leaf_value=[1.0, 2.0, 3.0],
        )
        assert tree.tree_id == 0
        assert tree.num_leaves == 3
        assert len(tree.leaf_value) == 3

    def test_validation_error(self) -> None:
        try:
            TreeData(
                tree_id=0,
                num_leaves=3,
                split_feature=[0],
                threshold=[0.5, 0.3],
                left_child=[-1, -2],
                right_child=[1, -3],
                leaf_value=[1.0, 2.0, 3.0],
            )
            assert False, "Should raise ValueError"
        except ValueError as e:
            assert "split_feature" in str(e)

    def test_branch_free_expression(self) -> None:
        tree = TreeData(
            tree_id=0,
            num_leaves=3,
            split_feature=[0, 1],
            threshold=[0.5, 0.3],
            left_child=[-1, 1],
            right_child=[-2, -3],
            leaf_value=[1.0, 2.0, 3.0],
        )
        expr = tree.get_branch_free_expression(0)
        assert "fv[0]" in expr
        assert "0.5" in expr


class TestModelParser:
    def test_parse_lightgbm_booster(self) -> None:
        model = create_test_model()
        parser = ModelParser()
        trees = parser.parse(model)
        assert len(trees) == 5
        assert all(isinstance(t, TreeData) for t in trees)

    def test_parse_invalid_type(self) -> None:
        parser = ModelParser()
        excRaised = False
        try:
            parser.parse(123)  # type: ignore
        except ValueError as e:
            excRaised = True
            assert "Unsupported model type" in str(e)
        assert excRaised, "Should raise ValueError"


class TestCPPGenerator:
    def test_generate(self) -> None:
        trees = [
            TreeData(
                tree_id=0,
                num_leaves=2,
                split_feature=[0],
                threshold=[0.5],
                left_child=[-1],
                right_child=[-2],
                leaf_value=[1.0, 2.0],
            )
        ]

        with tempfile.NamedTemporaryFile(mode="w", suffix=".hpp", delete=False) as f:
            output_path = Path(f.name)

        try:
            generator = CPPGenerator(namespace="test")
            generator.generate(trees, output_path)

            content = output_path.read_text()
            assert "#pragma once" in content
            assert "#include <vector>" in content
            assert "namespace test {" in content
            assert "predict_by_tree_0" in content
            assert "predict(" in content
        finally:
            output_path.unlink(missing_ok=True)

    def test_generate_without_namespace(self) -> None:
        trees = [
            TreeData(
                tree_id=0,
                num_leaves=2,
                split_feature=[0],
                threshold=[0.5],
                left_child=[-1],
                right_child=[-2],
                leaf_value=[1.0, 2.0],
            )
        ]

        with tempfile.NamedTemporaryFile(mode="w", suffix=".hpp", delete=False) as f:
            output_path = Path(f.name)

        try:
            generator = CPPGenerator(namespace=None)
            generator.generate(trees, output_path)

            content = output_path.read_text()
            assert "namespace" not in content
        finally:
            output_path.unlink(missing_ok=True)


class TestCGenerator:
    def test_generate(self) -> None:
        trees = [
            TreeData(
                tree_id=0,
                num_leaves=2,
                split_feature=[0],
                threshold=[0.5],
                left_child=[-1],
                right_child=[-2],
                leaf_value=[1.0, 2.0],
            )
        ]

        with tempfile.NamedTemporaryFile(mode="w", suffix=".h", delete=False) as f:
            output_path = Path(f.name)

        try:
            generator = CGenerator()
            generator.generate(trees, output_path)

            content = output_path.read_text()
            assert "#pragma once" in content
            assert "#include <stddef.h>" in content
            assert "static inline float" in content
            assert "predict_by_tree_0" in content
            assert "const float* fv" in content
            assert 'extern "C"' in content
        finally:
            output_path.unlink(missing_ok=True)


class TestGenHeader:
    def test_gen_header_cpp(self) -> None:
        model = create_test_model()

        with tempfile.NamedTemporaryFile(mode="w", suffix=".hpp", delete=False) as f:
            output_path = Path(f.name)

        try:
            gen_header(
                model, save_path=output_path, namespace="test", method="oblivious_simd"
            )

            content = output_path.read_text()
            assert "namespace test {" in content
            assert "inline float predict(" in content
            assert "predict_batch" in content
        finally:
            output_path.unlink(missing_ok=True)

    def test_gen_header_c(self) -> None:
        model = create_test_model()

        with tempfile.NamedTemporaryFile(mode="w", suffix=".h", delete=False) as f:
            output_path = Path(f.name)

        try:
            gen_header(model, save_path=output_path, cstyle=True)

            content = output_path.read_text()
            assert "template" not in content
            assert "std::vector" not in content
            assert "const float* fv" in content
        finally:
            output_path.unlink(missing_ok=True)

    def test_gen_header_invalid_path(self) -> None:
        model = create_test_model()
        excRaised = False
        try:
            gen_header(model, save_path="")  # type: ignore
        except ValueError:
            excRaised = True
        assert excRaised, "Should raise ValueError for empty path"

    def test_gen_header_float_type(self) -> None:
        model = create_test_model()

        with tempfile.NamedTemporaryFile(mode="w", suffix=".hpp", delete=False) as f:
            output_path = Path(f.name)

        try:
            gen_header(
                model,
                save_path=output_path,
                float_type="double",
                method="oblivious_hybrid",
            )

            content = output_path.read_text()
            assert "inline double predict(" in content
            assert "inline float predict(" not in content
        finally:
            output_path.unlink(missing_ok=True)

    def test_gen_header_c_with_namespace(self) -> None:
        model = create_test_model()

        with tempfile.NamedTemporaryFile(mode="w", suffix=".h", delete=False) as f:
            output_path = Path(f.name)

        try:
            gen_header(model, save_path=output_path, cstyle=True, namespace="ml")

            content = output_path.read_text()
            assert "ml_predict" in content
            assert "predict_by_ml_tree_0" in content
        finally:
            output_path.unlink(missing_ok=True)

    def test_gen_header_invalid_float_type(self) -> None:
        model = create_test_model()
        excRaised = False
        try:
            gen_header(model, save_path=_TMP_DIR / "test.hpp", float_type="int")  # type: ignore
        except ValueError as e:
            excRaised = True
            assert "float_type" in str(e)
        assert excRaised, "Should raise ValueError for invalid float_type"


class TestObliviousConversion:
    def test_to_oblivious_basic(self) -> None:
        tree = TreeData(
            tree_id=0,
            num_leaves=3,
            split_feature=[0, 1],
            threshold=[0.5, 0.3],
            left_child=[-1, -2],
            right_child=[1, -3],
            leaf_value=[1.0, 2.0, 3.0],
        )
        obl = tree.to_oblivious()
        assert obl.depth >= 1
        assert len(obl.feature_ids) == obl.depth
        assert len(obl.thresholds) == obl.depth
        assert len(obl.leaf_values) == 2**obl.depth
        assert 1.0 in obl.leaf_values
        assert 2.0 in obl.leaf_values
        assert 3.0 in obl.leaf_values

    def test_to_oblivious_single_leaf(self) -> None:
        tree = TreeData(
            tree_id=0,
            num_leaves=1,
            split_feature=[],
            threshold=[],
            left_child=[],
            right_child=[],
            leaf_value=[42.0],
        )
        obl = tree.to_oblivious()
        assert obl.depth == 0
        assert obl.leaf_values == [42.0]

    def test_get_oblivious_k(self) -> None:
        tree = TreeData(
            tree_id=0,
            num_leaves=3,
            split_feature=[0, 1],
            threshold=[0.5, 0.3],
            left_child=[-1, -2],
            right_child=[1, -3],
            leaf_value=[1.0, 2.0, 3.0],
        )
        k = tree.get_oblivious_k()
        assert k == 2

    def test_get_oblivious_k_single_leaf(self) -> None:
        tree = TreeData(
            tree_id=0,
            num_leaves=1,
            split_feature=[],
            threshold=[],
            left_child=[],
            right_child=[],
            leaf_value=[42.0],
        )
        k = tree.get_oblivious_k()
        assert k == 0

    def test_to_oblivious_max_k_exceeded(self) -> None:
        tree = TreeData(
            tree_id=0,
            num_leaves=3,
            split_feature=[0, 1],
            threshold=[0.5, 0.3],
            left_child=[-1, -2],
            right_child=[1, -3],
            leaf_value=[1.0, 2.0, 3.0],
        )
        excRaised = False
        try:
            tree.to_oblivious(max_k=1)
        except ValueError as e:
            excRaised = True
            assert "max_k" in str(e)
        assert excRaised, "Should raise ValueError when k > max_k"

    def test_get_oblivious_k_values(self) -> None:
        model = create_test_model(num_trees=5, num_features=10)
        k_values = get_oblivious_k_values(model)
        assert len(k_values) == 5
        assert all(isinstance(k, int) for k in k_values)
        assert all(k >= 0 for k in k_values)


class TestObliviousGenHeader:
    def test_oblivious_scalar_gen(self) -> None:
        """测试 oblivious_scalar 方法生成头文件."""
        model = create_test_model(num_trees=5, num_features=10)
        with tempfile.NamedTemporaryFile(suffix=".hpp", delete=False) as f:
            path = Path(f.name)
        try:
            gen_header(
                model,
                save_path=path,
                method="oblivious_scalar",
                namespace="test_os",
                merge_identical=False,
            )
            content = path.read_text()
            assert "namespace test_os" in content
            assert "fi[" in content
            assert "th[" in content
            assert "lv[" in content
            assert "predict(" in content
            assert "N_TREES = 5" in content
        finally:
            path.unlink(missing_ok=True)

    def test_oblivious_simd_gen(self) -> None:
        """测试 oblivious_simd 方法生成头文件."""
        model = create_test_model(num_trees=8, num_features=10)
        with tempfile.NamedTemporaryFile(suffix=".hpp", delete=False) as f:
            path = Path(f.name)
        try:
            gen_header(
                model,
                save_path=path,
                method="oblivious_simd",
                namespace="test_osimd",
                merge_identical=False,
            )
            content = path.read_text()
            assert "namespace test_osimd" in content
            assert "_mm256_i32gather_ps" in content
            assert "immintrin.h" in content
            assert "predict(" in content
        finally:
            path.unlink(missing_ok=True)

    def test_oblivious_simd_remainder(self) -> None:
        """测试 oblivious_simd 非整除情况 (remainder > 0)."""
        model = create_test_model(num_trees=13, num_features=10)
        with tempfile.NamedTemporaryFile(suffix=".hpp", delete=False) as f:
            path = Path(f.name)
        try:
            gen_header(
                model,
                save_path=path,
                method="oblivious_simd",
                merge_identical=False,
            )
            content = path.read_text()
            assert "REM = 5" in content  # 13 % 8 = 5 remainder
            assert "rfi[" in content
            assert "rth[" in content
        finally:
            path.unlink(missing_ok=True)


class TestXGBoostTextDump:
    """Test XGBoost text dump parsing (XGBoost 0.72+ compatibility)."""

    def test_parse_text_tree_basic(self) -> None:
        """Parse standard tree with 2 splits."""
        tree_text = """0:[f0<0.5] yes=1,no=2,missing=1
\t1:leaf=1.0
\t2:leaf=2.0"""
        from treemodel2cpp.core.parser import ModelParser

        tree = ModelParser._parse_xgboost_text_tree(tree_text)
        assert tree.num_leaves == 2
        assert tree.split_feature == [0]
        assert tree.threshold == [0.5]
        assert tree.leaf_value == [1.0, 2.0]

    def test_parse_text_tree_negative_threshold(self) -> None:
        """Parse tree with negative threshold (XGBoost real-world case)."""
        tree_text = """0:[f0<-0.714] yes=1,no=2,missing=2
\t1:leaf=-1.36
\t2:leaf=0.62"""
        from treemodel2cpp.core.parser import ModelParser

        tree = ModelParser._parse_xgboost_text_tree(tree_text)
        assert tree.threshold == [float(np.float32(-0.714))]
        assert tree.leaf_value == [-1.36, 0.62]

    def test_parse_text_tree_single_leaf(self) -> None:
        """Parse single-node tree (leaf only)."""
        tree_text = "0:leaf=0.123"
        from treemodel2cpp.core.parser import ModelParser

        tree = ModelParser._parse_xgboost_text_tree(tree_text)
        assert tree.num_leaves == 1
        assert tree.leaf_value == [0.123]
        assert tree.split_feature == []
        assert tree.threshold == []
        assert tree._compute_max_depth() == 0

    def test_parse_text_tree_deep(self) -> None:
        """Parse deep tree (depth=3, 8 leaves)."""
        tree_text = """0:[f0<0.5] yes=1,no=2,missing=1
\t1:[f1<0.3] yes=3,no=4,missing=3
\t\t3:leaf=0.1
\t\t4:leaf=0.2
\t2:[f1<0.7] yes=5,no=6,missing=5
\t\t5:leaf=0.3
\t\t6:leaf=0.4"""
        from treemodel2cpp.core.parser import ModelParser

        tree = ModelParser._parse_xgboost_text_tree(tree_text)
        assert tree.num_leaves == 4
        assert len(tree.split_feature) == 3
        assert len(tree.threshold) == 3

    def test_parse_text_tree_scientific_notation(self) -> None:
        """Parse threshold in scientific notation."""
        tree_text = """0:[f0<1.5e-3] yes=1,no=2,missing=1
\t1:leaf=1e-5
\t2:leaf=2.5e+2"""
        from treemodel2cpp.core.parser import ModelParser

        tree = ModelParser._parse_xgboost_text_tree(tree_text)
        assert abs(tree.threshold[0] - 0.0015) < 1e-10
        assert abs(tree.leaf_value[0] - 1e-5) < 1e-10
        assert abs(tree.leaf_value[1] - 250.0) < 1e-10


class TestXGBoostCrossValidation:
    """Cross-validate text dump vs JSON dump using current XGBoost version."""

    @pytest.mark.skipif(
        Version(__import__("xgboost").__version__) < Version("2.0.0"),
        reason="xgboost<2.0 incompatible with NumPy 2.x; requires xgboost>=2.0",
    )
    def test_text_vs_json_parse_consistency(self) -> None:
        """Verify text dump parsing matches JSON dump parsing."""
        import xgboost as xgb

        np.random.seed(42)
        X = np.random.randn(50, 5)
        y = X[:, 0] + X[:, 1]
        dtrain = xgb.DMatrix(X, label=y)
        params = {
            "max_depth": 4,
            "eta": 0.1,
            "objective": "reg:squarederror",
            "verbosity": 0,
        }
        model = xgb.train(params, dtrain, num_boost_round=10)

        from treemodel2cpp.core.parser import ModelParser

        parser = ModelParser()

        # Parse via JSON dump (default path for XGBoost >= 1.0)
        trees_json = parser._parse_xgboost(model)

        # Parse via text dump (fallback path)
        trees_text = parser._parse_xgboost_text(model, 10)

        # Compare
        assert len(trees_json) == len(trees_text)
        for t_json, t_text in zip(trees_json, trees_text):
            assert t_json.num_leaves == t_text.num_leaves
            assert t_json.split_feature == t_text.split_feature
            for th_j, th_t in zip(t_json.threshold, t_text.threshold):
                assert abs(th_j - th_t) < 1e-6
            for lv_j, lv_t in zip(t_json.leaf_value, t_text.leaf_value):
                assert abs(lv_j - lv_t) < 1e-6

    @pytest.mark.skipif(
        Version(__import__("xgboost").__version__) < Version("2.0.0"),
        reason="xgboost<2.0 incompatible with NumPy 2.x; requires xgboost>=2.0",
    )
    def test_build_so_from_xgboost_model(self) -> None:
        """Build .so from XGBoost model and verify prediction."""
        import ctypes
        import xgboost as xgb

        np.random.seed(42)
        X = np.random.randn(50, 5)
        y = X[:, 0] + X[:, 1]
        dtrain = xgb.DMatrix(X, label=y)
        params = {
            "max_depth": 3,
            "eta": 1.0,
            "objective": "reg:squarederror",
            "verbosity": 0,
        }
        model = xgb.train(params, dtrain, num_boost_round=5)

        import treemodel2cpp

        with tempfile.NamedTemporaryFile(suffix=".so", delete=False) as f:
            so_path = Path(f.name)

        try:
            treemodel2cpp.build_so(model, save_path=so_path, method="branch_free")

            lib = ctypes.CDLL(str(so_path))
            lib.predict.restype = ctypes.c_float
            lib.predict.argtypes = [ctypes.POINTER(ctypes.c_float)]

            # Test prediction
            test_fv = X[0]
            c_val = lib.predict((ctypes.c_float * 5)(*test_fv))
            py_val = model.predict(xgb.DMatrix(test_fv.reshape(1, -1)))[0]

            assert abs(c_val - py_val) < 1e-5, f"C={c_val}, Py={py_val}"
        finally:
            so_path.unlink(missing_ok=True)


def run_tests() -> None:
    test_classes = [
        TestTreeData(),
        TestModelParser(),
        TestCPPGenerator(),
        TestCGenerator(),
        TestGenHeader(),
        TestObliviousConversion(),
        TestObliviousGenHeader(),
        TestXGBoostTextDump(),
        TestXGBoostCrossValidation(),
    ]

    passed = 0
    failed = 0

    for test_obj in test_classes:
        for method_name in dir(test_obj):
            if method_name.startswith("test_"):
                method = getattr(test_obj, method_name)
                try:
                    method()
                    passed += 1
                    print(f"  PASS: {test_obj.__class__.__name__}.{method_name}")
                except AssertionError as e:
                    failed += 1
                    print(f"  FAIL: {test_obj.__class__.__name__}.{method_name} - {e}")
                except Exception as e:
                    failed += 1
                    print(f"  ERROR: {test_obj.__class__.__name__}.{method_name} - {e}")

    print(f"\nResults: {passed} passed, {failed} failed")
    if failed > 0:
        sys.exit(1)


if __name__ == "__main__":
    run_tests()
