"""Runs test cases in real NumPy and saves the answers for the Java tests.

Usage: python tools/make_expected.py

Every line of an output file is one case:  name <tab> dtype <tab> shape <tab> values
  in|x           an input array called x
  add|x|y        the result of x + y
If NumPy raises an error for a case, the dtype is "error", and NumJa must raise one too.
"""
import os
import warnings

import numpy as np

warnings.filterwarnings("ignore")  # divisions by zero are part of the tests
OUTPUT = os.path.join(os.path.dirname(__file__), "..", "src", "test", "resources", "expected")


class Cases:
    def __init__(self):
        self.lines = []
        self.inputs = {}

    def add_input(self, name, array):
        self.inputs[name] = array
        self.write("in|" + name, array)

    def case(self, name, function):
        """name is "operation|input|input|...". The function gets the inputs that exist by that name."""
        arrays = [self.inputs[part] for part in name.split("|")[1:] if part in self.inputs]
        try:
            self.write(name, np.asarray(function(*arrays)))
        except (ValueError, IndexError, TypeError, np.linalg.LinAlgError):
            self.lines.append(f"{name}\terror\t\t")

    def write(self, name, array):
        shape = ",".join(str(n) for n in array.shape)
        values = " ".join(repr(v) for v in array.ravel().tolist())
        self.lines.append(f"{name}\t{array.dtype}\t{shape}\t{values}")

    def save(self, filename):
        os.makedirs(OUTPUT, exist_ok=True)
        with open(os.path.join(OUTPUT, filename), "w", newline="\n") as f:
            f.write("\n".join(self.lines) + "\n")
        print(filename, len(self.lines), "lines")


BINARY = {
    "add": np.add, "subtract": np.subtract, "multiply": np.multiply, "divide": np.divide,
    "maximum": np.maximum, "minimum": np.minimum,
}


def arrays_core():
    c = Cases()
    rng = np.random.default_rng(1)

    # Broadcasting: every pair of these shapes, also the ones that do not fit.
    shapes = [(), (1,), (3,), (4,), (0,), (3, 1), (1, 4), (3, 4), (0, 4), (2, 3, 4), (2, 1, 1), (2, 1, 4)]
    names = []
    for shape in shapes:
        name = "s" + "x".join(str(n) for n in shape)
        c.add_input(name, np.asarray(np.round(rng.normal(size=shape) * 4, 2)))
        names.append(name)
    for a in names:
        for b in names:
            c.case(f"add|{a}|{b}", np.add)
            c.case(f"subtract|{a}|{b}", np.subtract)

    # Promotion: every pair of dtypes with every operation.
    types = {}
    for dtype in ["bool", "int32", "int64", "float32", "float64"]:
        types[dtype] = np.array([0, 1, 5, 7, 2, 3]).astype(dtype)
        c.add_input(dtype, types[dtype])
        for target in ["bool", "int32", "int64", "float32", "float64"]:
            c.case(f"astype_{target}|{dtype}", lambda a: a.astype(target))
    for a in types:
        for b in types:
            for op, function in BINARY.items():
                c.case(f"{op}|{a}|{b}", function)
    # Scalars follow the dtype of the array.
    for a in types:
        c.case(f"add_int_scalar|{a}", lambda x: x + 2)
        c.case(f"add_float_scalar|{a}", lambda x: x + 2.5)
        c.case(f"divide_int_scalar|{a}", lambda x: x / 2)
        c.case(f"scalar_divide|{a}", lambda x: 1.0 / x)
    c.add_input("big32", np.array([2**31 - 1, -2**31], dtype="int32"))
    c.add_input("big64", np.array([2**63 - 1, 2**53 + 1, -2**63], dtype="int64"))
    c.add_input("fractions", np.array([-2.7, -0.5, 0.5, 2.7]))
    c.case("add_int_scalar|big32", lambda x: x + 2)
    c.case("add_int_scalar|big64", lambda x: x + 2)
    c.case("multiply|big32|big32", np.multiply)
    for target in ["bool", "int32", "int64", "float32"]:
        c.case(f"astype_{target}|fractions", lambda a: a.astype(target))
    c.case("astype_int32|big64", lambda a: a.astype("int32"))

    # Special values.
    c.add_input("special", np.array([0.0, 1.0, -1.0, np.inf, -np.inf, np.nan]))
    c.add_input("special2", np.array([[0.0], [2.0], [np.nan]]))
    for op, function in BINARY.items():
        c.case(f"{op}|special|special2", function)
    for op in ["exp", "log", "sqrt", "sin", "cos", "tanh", "abs", "negative"]:
        for a in ["special", "s3x4", "s2x3x4", "s0x4", "int32", "int64", "float32"]:
            c.case(f"{op}|{a}", getattr(np, op))

    # Powers.
    c.case("power|int64|int64", np.power)
    c.case("power|int32|int32", np.power)
    c.case("power|float64|int64", np.power)
    c.add_input("negative_int", np.array([-1, -2, 0, 1, 1, 1]))
    c.case("power|int64|negative_int", np.power)

    # Views.
    c.case("transpose|s2x3x4", lambda a: a.T)
    c.case("transpose|s4", lambda a: a.T)
    c.case("transpose|s", lambda a: a.T)
    for axes in ["1,0,2", "2,0,1", "-1,0,1", "0,1", "0,0,1", "0,1,3"]:
        c.case(f"transpose_axes|s2x3x4|{axes}", lambda a: a.transpose([int(n) for n in axes.split(",")]))
    for shape in ["24", "-1", "4,6", "6,-1", "2,3,2,2", "2,-1,1,4", "5,5", "-1,-1", "-1,5", "1,24,1", "-2,12"]:
        target = [int(n) for n in shape.split(",")]
        c.case(f"reshape|s2x3x4|{shape}", lambda a: a.reshape(target))
        c.case(f"transpose_reshape|s2x3x4|{shape}", lambda a: a.transpose(0, 2, 1).reshape(target))
    c.case("reshape|s0x4|0,7", lambda a: a.reshape(0, 7))
    c.case("reshape|s0x4|-1,2", lambda a: a.reshape(-1, 2))
    c.case("reshape|s0x4|3", lambda a: a.reshape(3))
    c.case("reshape|s1|1,1,1", lambda a: a.reshape(1, 1, 1))
    c.case("add_transposed|s3x4|s3x4", lambda a, b: a.T + b.T)
    c.case("add_transposed|s2x3x4|s1x4", lambda a, b: a.T + b.T)
    for text in ["1", "0:2", ":, 1", "1, 2, 3", ":, :, 1:3", "1:1", "1:9", "2:1", "0, 1:", "5", ":, :, :, 0"]:
        c.case(f"slice|s2x3x4|{text}", lambda a: eval(f"a[{text}]"))
    for shape in ["3,4", "2,3,4", "4,3"]:
        target = [int(n) for n in shape.split(",")]
        c.case(f"broadcast_to|s4|{shape}", lambda a: np.broadcast_to(a, target))

    # Matrix multiplication, also for vectors, stacks, empty arrays and wrong shapes.
    shapes = [(3,), (4,), (3, 4), (4, 3), (1, 3), (2, 3, 4), (2, 4, 3), (5, 1, 4, 3), (0, 3), (3, 0)]
    names = []
    for shape in shapes:
        name = "m" + "x".join(str(n) for n in shape)
        c.add_input(name, np.round(rng.normal(size=shape), 3))
        names.append(name)
    for a in names:
        for b in names:
            c.case(f"matmul|{a}|{b}", np.matmul)
    for dtype in ["bool", "int32", "int64", "float32"]:
        c.add_input("left_" + dtype, np.arange(6).reshape(2, 3).astype(dtype))
        c.add_input("right_" + dtype, np.arange(12).reshape(3, 4).astype(dtype))
        c.case(f"matmul|left_{dtype}|right_{dtype}", np.matmul)
    c.case("matmul|left_int32|right_float32", np.matmul)

    # Whole-array results.
    for op in ["sum", "mean", "max", "min", "argmax"]:
        for a in ["s2x3x4", "s3x4", "s1", "s", "bool", "int32", "int64", "float32", "float64"]:
            if a == "bool" and op in ["max", "min"]:
                continue
            c.case(f"{op}|{a}", getattr(np, op))
    c.case("sum|s0", np.sum)
    c.case("max|s0", np.max)
    c.case("argmax|s0", np.argmax)
    c.save("arrays_core.tsv")


if __name__ == "__main__":
    arrays_core()
