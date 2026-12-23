package numja;

import java.util.HashMap;
import java.util.Map;
import java.util.function.BinaryOperator;
import java.util.function.UnaryOperator;
import java.util.stream.Stream;
import org.junit.jupiter.api.DynamicTest;
import org.junit.jupiter.api.TestFactory;

// Dtypes, broadcasting, views, matmul: compared with real NumPy.
class ArraysCoreTest {
    private final Map<String, Expected.Operation> operations = new HashMap<>();

    private void one(String name, UnaryOperator<ndarray> f) {
        operations.put(name, (arrays, options) -> f.apply(arrays[0]));
    }

    private void two(String name, BinaryOperator<ndarray> f) {
        // "add|x|x" has the same input twice, so both are always in the list.
        operations.put(name, (arrays, options) -> f.apply(arrays[0], arrays[1]));
    }

    @TestFactory
    Stream<DynamicTest> sameAsNumPy() {
        two("add", np::add);
        two("subtract", np::subtract);
        two("multiply", np::multiply);
        two("divide", np::divide);
        two("maximum", np::maximum);
        two("minimum", np::minimum);
        two("power", np::power);
        two("matmul", np::matmul);
        two("add_transposed", (a, b) -> a.T().add(b.T()));
        for (DType type : DType.values()) {
            one("astype_" + type, a -> a.astype(type));
        }
        one("add_int_scalar", a -> a.add(2));
        one("add_float_scalar", a -> a.add(2.5));
        one("divide_int_scalar", a -> a.divide(2));
        one("scalar_divide", a -> np.divide(1.0, a));
        one("exp", np::exp);
        one("log", np::log);
        one("sqrt", np::sqrt);
        one("sin", np::sin);
        one("cos", np::cos);
        one("tanh", np::tanh);
        one("abs", np::abs);
        one("negative", np::negative);
        one("sum", np::sum);
        one("mean", np::mean);
        one("max", np::max);
        one("min", np::min);
        one("argmax", np::argmax);
        one("transpose", ndarray::T);
        operations.put("transpose_axes", (a, o) -> a[0].transpose(Expected.ints(o[0])));
        operations.put("reshape", (a, o) -> a[0].reshape(Expected.ints(o[0])));
        operations.put("transpose_reshape", (a, o) -> a[0].transpose(0, 2, 1).reshape(Expected.ints(o[0])));
        operations.put("broadcast_to", (a, o) -> a[0].broadcastTo(Expected.ints(o[0])));
        operations.put("slice", (a, o) -> a[0].get(o[0]));
        return Expected.tests("arrays_core.tsv", operations);
    }
}
