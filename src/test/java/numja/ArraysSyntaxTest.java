package numja;

import java.util.HashMap;
import java.util.Map;
import java.util.function.BinaryOperator;
import java.util.function.UnaryOperator;
import java.util.stream.Stream;
import org.junit.jupiter.api.DynamicTest;
import org.junit.jupiter.api.TestFactory;

// Slices, masks, results along an axis, joining, sorting, linear algebra: compared with real NumPy.
class ArraysSyntaxTest {
    private final Map<String, Expected.Operation> operations = new HashMap<>();

    private interface AxisOperation {
        ndarray apply(ndarray a, int axis);
    }

    private void one(String name, UnaryOperator<ndarray> f) {
        operations.put(name, (a, o) -> f.apply(a[0]));
    }

    private void two(String name, BinaryOperator<ndarray> f) {
        operations.put(name, (a, o) -> f.apply(a[0], a[1]));
    }

    private void axis(String name, AxisOperation f) {
        operations.put(name, (a, o) -> f.apply(a[0], Integer.parseInt(o[0])));
    }

    // "sum|a" uses the whole array and "sum|a|1" uses axis 1.
    private void reduction(String name, UnaryOperator<ndarray> all, AxisOperation f, AxisOperation keepdims) {
        operations.put(name, (a, o) -> o.length == 0 ? all.apply(a[0]) : f.apply(a[0], Integer.parseInt(o[0])));
        axis(name + "_keepdims", keepdims);
        axis(name + "_of_transposed", (a, axis) -> f.apply(a.T(), axis));
    }

    private static ndarray changed(ndarray a, java.util.function.Consumer<ndarray> change) {
        ndarray copy = a.copy();
        change.accept(copy);
        return copy;
    }

    @TestFactory
    Stream<DynamicTest> sameAsNumPy() {
        operations.put("slice", (a, o) -> a[0].get(o[0]));
        operations.put("set", (a, o) -> changed(a[0], copy -> copy.set(o[0], 5)));
        one("set_reversed", a -> changed(a, copy -> copy.set(":", copy.get("::-1"))));

        two("gt", ndarray::gt);
        two("ge", ndarray::ge);
        two("lt", ndarray::lt);
        two("le", ndarray::le);
        two("eq", ndarray::eq);
        two("ne", ndarray::ne);
        one("gt_zero", a -> a.gt(0));
        one("ge_zero", a -> a.ge(0));
        one("lt_zero", a -> a.lt(0));
        one("le_zero", a -> a.le(0));
        one("eq_zero", a -> a.eq(0));
        one("ne_zero", a -> a.ne(0));
        one("gt_half", a -> a.gt(0.5));
        one("ge_half", a -> a.ge(0.5));
        one("lt_half", a -> a.lt(0.5));
        one("le_half", a -> a.le(0.5));
        one("eq_half", a -> a.eq(0.5));
        one("ne_half", a -> a.ne(0.5));

        one("mask_positive", a -> a.get(a.gt(0)));
        one("mask_none", a -> a.get(np.isnan(a)));
        one("set_mask", a -> changed(a, copy -> copy.set(copy.gt(0), 9)));
        two("mask", ndarray::get);
        one("where_positive", a -> np.where(a.gt(0), a, -1));
        one("where_float", a -> np.where(a.gt(0), 0.5, a));
        operations.put("where", (a, o) -> np.where(a[0], a[1], a[2]));
        two("and", ndarray::and);
        two("or", ndarray::or);
        one("not", ndarray::not);

        reduction("sum", np::sum, np::sum, (a, axis) -> np.sum(a, axis, true));
        reduction("mean", np::mean, np::mean, (a, axis) -> np.mean(a, axis, true));
        reduction("std", np::std, np::std, (a, axis) -> np.std(a, axis, true));
        reduction("var", np::var, np::var, (a, axis) -> np.var(a, axis, true));
        reduction("max", np::max, np::max, (a, axis) -> np.max(a, axis, true));
        reduction("min", np::min, np::min, (a, axis) -> np.min(a, axis, true));
        reduction("argmax", np::argmax, np::argmax, (a, axis) -> np.argmax(a, axis, true));
        reduction("argmin", np::argmin, np::argmin, (a, axis) -> np.argmin(a, axis, true));
        reduction("any", np::any, np::any, (a, axis) -> np.any(a, axis, true));
        reduction("all", np::all, np::all, (a, axis) -> np.all(a, axis, true));
        axis("var_ddof", (a, axis) -> np.var(a, axis, false, 1));
        two("chain", (a, b) -> a.add(b).mul(2).T().sum(0));

        operations.put("concatenate", (a, o) -> np.concatenate(a, Integer.parseInt(o[0])));
        operations.put("stack", (a, o) -> np.stack(a, Integer.parseInt(o[0])));
        axis("expand_dims", np::expandDims);
        axis("squeeze_axis", np::squeeze);
        axis("split_two", (a, axis) -> np.split(a, 2, axis)[1]);
        axis("split_at", (a, axis) -> np.split(a, new int[] {1, -1}, axis)[1]);
        one("squeeze", np::squeeze);
        one("unique", np::unique);
        one("clip", a -> np.clip(a, 1, 3));
        one("clip_float", a -> np.clip(a, 1.5, 9.5));
        axis("sort", np::sort);
        axis("argsort", np::argsort);
        axis("softmax", np::softmax);

        one("inv", np.linalg::inv);
        one("det", np.linalg::det);
        one("norm", np.linalg::norm);
        axis("norm_axis", np.linalg::norm);
        two("solve", np.linalg::solve);

        operations.put("eye", (a, o) -> np.eye(3));
        operations.put("arange_float", (a, o) -> np.arange(0, 1, 0.1));
        operations.put("arange_back", (a, o) -> np.arange(5, 0, -2));
        operations.put("linspace", (a, o) -> np.linspace(0, 1, 7));
        return Expected.tests("arrays_syntax.tsv", operations);
    }

    @TestFactory
    Stream<DynamicTest> printsLikeNumPy() {
        one("print", a -> a);
        return Expected.tests("printing.tsv", operations);
    }
}
