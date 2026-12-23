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

    def text(self, name):
        """The printed text of an input. New lines are saved as \\n."""
        text = str(self.inputs[name.split("|")[1]]).replace("\n", "\\n")
        self.lines.append(f"{name}\ttext\t\t{text}")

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


def arrays_syntax():
    c = Cases()
    rng = np.random.default_rng(2)
    c.add_input("a", np.arange(24).reshape(2, 3, 4))
    c.add_input("b", np.round(rng.normal(size=(4, 5)) * 3, 1))
    c.add_input("ties", rng.integers(0, 4, size=(5, 6)))
    c.add_input("f32", np.round(rng.normal(size=(3, 4)), 2).astype("float32"))
    c.add_input("i32", rng.integers(-9, 9, size=(3, 4)).astype("int32"))
    c.add_input("flags", np.array([[True, False, True], [True, True, True]]))
    c.add_input("nans", np.array([[1.0, np.nan, 3.0], [-np.inf, 0.0, np.inf]]))
    c.add_input("line", np.arange(10))
    c.add_input("one", np.array([[[5.0]]]))
    c.add_input("empty", np.zeros((0, 3)))
    c.add_input("scalar", np.array(2.5))

    # Slices, right and wrong ones.
    slices = ["1", "-1", ":", "::2", "::-1", "1:3", "-2:", ":-1", "1::2", "8:2:-2", "-1:-4:-1", "20:", ":20", "-20:3",
              "20::-1", ":-20:-1", "5:2", "2:5:-1", "::100", "::-100", "...", "0:0", "10", "-11", "::0"]
    for text in slices:
        c.case(f"slice|line|{text}", lambda a: eval(f"a[{text}]"))
    slices = ["1:3, :, -1", "0, ...", "..., 0", "..., ::-1", "1, ..., 2", ":, 1", "::-1, ::-1, ::-1", "-1, -1, -1",
              "0, 1:, ::2", "1, 1, 1, ...", "..., 1, 1, 1", "0,", "0, 0, 0, 0", "..., ...", "5", ":, 3", ":, 5:, :"]
    for text in slices:
        c.case(f"slice|a|{text}", lambda a: eval(f"a[{text}]"))
    c.case("slice|scalar|...", lambda a: a[...])
    c.case("slice|scalar|0", lambda a: a[0])
    c.case("slice|empty|::-1", lambda a: a[::-1])
    c.case("slice|empty|0", lambda a: a[0])

    def assign(a, text, value):
        a = a.copy()
        exec(f"a[{text}] = value")
        return a
    for text in ["0, :", "::-1", "..., -1", "1, 1, 1", ":, ::2, 1:3"]:
        c.case(f"set|a|{text}", lambda a: assign(a, text, 5))
    c.case("set_reversed|line", lambda a: a[::-1].copy())

    # Comparisons, masks and where.
    for op, symbol in [("gt", ">"), ("ge", ">="), ("lt", "<"), ("le", "<="), ("eq", "=="), ("ne", "!=")]:
        c.case(f"{op}|nans|nans", lambda a, b: eval(f"a {symbol} b"))
        c.case(f"{op}|f32|i32", lambda a, b: eval(f"a {symbol} b"))
        c.case(f"{op}|a|line", lambda a, b: eval(f"a {symbol} b") if a.shape[-1] == b.shape[-1] else np.add(a, b))
        for x in ["a", "b", "f32", "i32", "flags", "nans", "empty"]:
            c.case(f"{op}_zero|{x}", lambda a: eval(f"a {symbol} 0"))
            c.case(f"{op}_half|{x}", lambda a: eval(f"a {symbol} 0.5"))
    for x in ["a", "b", "f32", "i32", "nans", "empty"]:
        c.case(f"mask_positive|{x}", lambda a: a[a > 0])
        c.case(f"mask_none|{x}", lambda a: a[a != a - 0] if x != "nans" else a[np.isnan(a)])
        c.case(f"where_positive|{x}", lambda a: np.where(a > 0, a, -1))
        c.case(f"where_float|{x}", lambda a: np.where(a > 0, 0.5, a))
        c.case(f"set_mask|{x}", lambda a: np.where(a > 0, 9, a).astype(a.dtype))
    c.add_input("rows", np.array([True, False]))
    c.add_input("rows3", np.array([True, False, True]))
    c.case("mask|a|rows", lambda a, m: a[m])
    c.case("mask|a|rows3", lambda a, m: a[m])
    c.case("mask|a|flags", lambda a, m: a[m])
    c.add_input("picks", np.array([[1, 0], [-1, 1]]))
    c.add_input("bad_picks", np.array([7]))
    c.case("mask|a|picks", lambda a, m: a[m])
    c.case("mask|a|bad_picks", lambda a, m: a[m])
    c.case("where|flags|rows3|nans", np.where)
    c.case("where|flags|line|nans", np.where)
    c.case("and|flags|rows3", np.logical_and)
    c.case("or|flags|rows3", np.logical_or)
    c.case("not|flags", np.logical_not)

    # Results along an axis.
    for op in ["sum", "mean", "std", "var", "max", "min", "argmax", "argmin", "any", "all"]:
        function = getattr(np, op)
        for x in ["a", "b", "ties", "f32", "i32", "flags", "nans", "one", "empty", "scalar"]:
            c.case(f"{op}|{x}", lambda a: function(a))
            if x == "scalar":
                # NumPy is not consistent here: sum accepts axis=0 without any axis, mean does not.
                # NumJa always gives an error, so there is nothing to compare.
                continue
            for axis in [0, 1, 2, -1, -3]:
                c.case(f"{op}|{x}|{axis}", lambda a: function(a, axis=axis))
                c.case(f"{op}_keepdims|{x}|{axis}", lambda a: function(a, axis=axis, keepdims=True))
        c.case(f"{op}_of_transposed|a|1", lambda a: function(a.T, axis=1))
    c.case("var_ddof|b|1", lambda a: np.var(a, axis=1, ddof=1))
    c.case("chain|a|a", lambda a, b: ((a + b) * 2).T.sum(axis=0))

    # Joining, cutting and sorting.
    for axis in [0, 1, 2, -1, 3]:
        c.case(f"concatenate|a|a|{axis}", lambda a, b: np.concatenate([a, b], axis=axis))
        c.case(f"stack|a|a|{axis}", lambda a, b: np.stack([a, b], axis=axis))
        c.case(f"expand_dims|a|{axis}", lambda a: np.expand_dims(a, axis))
        c.case(f"squeeze_axis|one|{axis}", lambda a: np.squeeze(a, axis))
        c.case(f"split_two|a|{axis}", lambda a: np.split(a, 2, axis)[1])
        c.case(f"split_at|a|{axis}", lambda a: np.split(a, [1, -1], axis)[1])
    c.case("concatenate|f32|i32|0", lambda a, b: np.concatenate([a, b]))
    c.case("concatenate|empty|flags|0", lambda a, b: np.concatenate([a, b]))
    c.case("concatenate|a|b|0", lambda a, b: np.concatenate([a, b]))
    c.case("concatenate|scalar|scalar|0", lambda a, b: np.concatenate([a, b]))
    c.case("stack|a|b|0", lambda a, b: np.stack([a, b]))
    c.case("squeeze|one", np.squeeze)
    c.case("squeeze|a", np.squeeze)
    for x in ["a", "b", "ties", "f32", "i32", "flags", "nans", "empty", "line"]:
        c.case(f"unique|{x}", np.unique)
        c.case(f"clip|{x}", lambda a: np.clip(a, 1, 3) if a.dtype != bool else np.clip(a.astype(int), 1, 3))
        for axis in [0, 1, -1]:
            c.case(f"sort|{x}|{axis}", lambda a: np.sort(a, axis=axis))
            c.case(f"argsort|{x}|{axis}", lambda a: np.argsort(a, axis=axis, kind="stable"))
    c.case("clip_float|a", lambda a: np.clip(a, 1.5, 9.5))
    for axis in [0, 1, -1]:
        c.case(f"softmax|b|{axis}", lambda a: np.exp(a) / np.exp(a).sum(axis=axis, keepdims=True))

    # Linear algebra.
    square = np.round(rng.normal(size=(5, 5)), 2)
    square[0, 0] = 0  # needs a row swap
    c.add_input("square", square)
    c.add_input("square32", square.astype("float32"))
    c.add_input("whole", np.array([[2, 1], [7, 4]]))
    c.add_input("singular", np.array([[1.0, 2.0], [2.0, 4.0]]))
    c.add_input("right1", np.round(rng.normal(size=5), 2))
    c.add_input("right2", np.round(rng.normal(size=(5, 2)), 2))
    c.add_input("no_rows", np.zeros((0, 0)))
    for x in ["square", "square32", "whole", "singular", "b", "a", "no_rows"]:
        c.case(f"inv|{x}", np.linalg.inv)
        c.case(f"det|{x}", np.linalg.det)
        c.case(f"norm|{x}", np.linalg.norm)
    c.case("norm_axis|b|1", lambda a: np.linalg.norm(a, axis=1))
    c.case("solve|square|right1", np.linalg.solve)
    c.case("solve|square|right2", np.linalg.solve)
    c.case("solve|singular|whole", np.linalg.solve)
    c.case("solve|square|whole", np.linalg.solve)

    # Creating arrays.
    c.case("eye|3", lambda: np.eye(3))
    c.case("arange_float|0", lambda: np.arange(0, 1, 0.1))
    c.case("arange_back|0", lambda: np.arange(5, 0, -2))
    c.case("linspace|0", lambda: np.linspace(0, 1, 7))
    c.save("arrays_syntax.tsv")


def printing():
    c = Cases()
    rng = np.random.default_rng(3)
    arrays = [
        np.arange(24).reshape(2, 3, 4) / 7, np.arange(3), np.array([-5, 10, 100]), np.arange(40), np.arange(1000),
        np.arange(1001), np.arange(1200).reshape(30, 40), np.arange(1500).reshape(3, 500), np.arange(2000).reshape(500, 4),
        np.arange(1100.0) / 3, np.arange(3000).reshape(10, 10, 30), np.arange(1, 1300).reshape(3, 433) * 1.5,
        np.array([1e10, 1]), np.array([1e-5, 1]), np.array([1e-5]), np.array([1e300, -1e-300]), np.array([1e8]),
        np.array([99999999.0]), np.array([123456.789, 1]), np.array([1e16, 1]), np.array([0.0, 1234.5]),
        np.array([1, np.nan, np.inf]), np.array([-np.inf, 1.25]), np.array([np.nan]), np.array([np.nan, 1e20]),
        np.array([True, False]), np.array([True, True]), np.array([]), np.zeros((0, 3)), np.zeros((2, 0, 3)),
        np.array(3.5), np.array(2.0), np.array(1e16), np.array(1e-5), np.array(123456789.123), np.array(-0.0), np.array(7),
        np.array(True), np.array(np.nan), np.array(1.5e-7), np.array(0.0001),
        np.array([0.1, 0.25], "f4"), np.array([1 / 3, 2 / 3], "f4"), np.array([1e10, 1], "f4"), np.array(0.1, "f4"),
        np.array([[1.5, -2], [300, 4]]), np.array([-0.0, 0.0]), np.zeros((2, 2)), np.array([0.5, 0.123456789123]),
        rng.normal(size=(3, 4)), rng.normal(size=20), rng.normal(size=(2, 12)) * 100, rng.normal(size=(4, 4)) * 1e-6,
        rng.normal(size=(3, 3)).astype("f4"), np.arange(6, dtype="i4").reshape(2, 3), np.array([[[[1]]]]),
        np.array([0.00012, 0.05]), np.array([999.9999999999, 1.0]), np.array([2**63 - 1, -2**63]),
    ]
    for i, array in enumerate(arrays):
        c.add_input(f"p{i}", array)
        c.text(f"print|p{i}")
    c.save("printing.tsv")


def optimizers():
    """Five steps of each optimizer, written out with the formulas from the papers."""
    c = Cases()
    start = np.array([[1.0, -2.0, 0.5]])
    c.add_input("start", start)

    def gradient(w):
        return 2 * w * np.array([[1.0, 10.0, 0.1]])

    w = start
    for _ in range(5):
        w = w - 0.01 * gradient(w)
    c.write("sgd|start", w)

    w, velocity = start, 0
    for _ in range(5):
        velocity = 0.9 * velocity + gradient(w)
        w = w - 0.01 * velocity
    c.write("momentum|start", w)

    w, m, v = start, 0, 0
    for t in range(1, 6):
        g = gradient(w)
        m = 0.9 * m + 0.1 * g
        v = 0.999 * v + 0.001 * g**2
        w = w - 0.01 * (m / (1 - 0.9**t)) / (np.sqrt(v / (1 - 0.999**t)) + 1e-8)
    c.write("adam|start", w)
    c.save("optimizers.tsv")


def npy_files():
    """Files written by NumPy itself. The Java tests read them, and write the first ones again byte by byte."""
    folder = os.path.join(OUTPUT, "npy")
    os.makedirs(folder, exist_ok=True)
    a = np.arange(24).reshape(2, 3, 4) / 7
    arrays = {
        "float64": a, "float32": a.astype("f4"), "int64": np.arange(12345), "int32": np.arange(6, dtype="i4").reshape(3, 2),
        "bool": np.array([True, False, True]), "scalar": np.array(2.5), "empty": np.zeros((0, 3)),
        "fortran": np.asfortranarray(a), "big_endian": a.astype(">f8"), "unsupported": np.array([1 + 2j]),
    }
    for name, array in arrays.items():
        np.save(os.path.join(folder, name + ".npy"), array)
    with open(os.path.join(folder, "version2.npy"), "wb") as f:
        np.lib.format.write_array(f, a, version=(2, 0))
    print("npy", len(arrays) + 1, "files")


if __name__ == "__main__":
    arrays_core()
    arrays_syntax()
    printing()
    optimizers()
    npy_files()
