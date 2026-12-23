package numja;

import static org.junit.jupiter.api.Assertions.assertArrayEquals;
import static org.junit.jupiter.api.Assertions.assertEquals;
import static org.junit.jupiter.api.Assertions.assertThrows;
import static org.junit.jupiter.api.Assertions.assertTrue;
import static org.junit.jupiter.api.Assertions.fail;

import java.io.BufferedReader;
import java.io.IOException;
import java.io.InputStreamReader;
import java.nio.charset.StandardCharsets;
import java.util.Arrays;
import java.util.HashMap;
import java.util.List;
import java.util.Map;
import java.util.stream.Collectors;
import java.util.stream.Stream;
import org.junit.jupiter.api.DynamicTest;

// Replays the cases that tools/make_expected.py calculated with real NumPy.
public final class Expected {
    // arrays: the inputs of the case.   options: the other parts of its name, such as "1:3, :".
    public interface Operation {
        ndarray run(ndarray[] arrays, String[] options);
    }

    private static final class Line {
        final String name;
        final String dtype;
        final int[] shape;
        final String[] values;
        final String text;

        Line(String line) {
            String[] fields = line.split("\t", -1);
            name = fields[0];
            dtype = fields[1];
            shape = ints(fields[2]);
            text = fields[3];
            values = fields[3].isEmpty() ? new String[0] : fields[3].split(" ");
        }
    }

    // One JUnit test per case in the file.
    public static Stream<DynamicTest> tests(String file, Map<String, Operation> operations) {
        List<Line> lines = read(file);
        Map<String, ndarray> inputs = new HashMap<>();
        for (Line line : lines) {
            if (line.name.startsWith("in|")) inputs.put(line.name.substring(3), toArray(line));
        }
        return lines.stream()
            .filter(line -> !line.name.startsWith("in|"))
            .map(line -> DynamicTest.dynamicTest(line.name, () -> check(line, inputs, operations)));
    }

    private static void check(Line line, Map<String, ndarray> inputs, Map<String, Operation> operations) {
        String[] parts = line.name.split("\\|");
        Operation operation = operations.get(parts[0]);
        if (operation == null) fail("no Java code for the operation " + parts[0]);
        String[] rest = Arrays.copyOfRange(parts, 1, parts.length);
        ndarray[] arrays = Arrays.stream(rest).filter(inputs::containsKey).map(inputs::get).toArray(ndarray[]::new);
        String[] options = Arrays.stream(rest).filter(part -> !inputs.containsKey(part)).toArray(String[]::new);

        if (line.dtype.equals("error")) {
            RuntimeException e = assertThrows(RuntimeException.class, () -> operation.run(arrays, options));
            // A clear message of our own, not a crash inside Java.
            assertTrue(e instanceof numja.exceptions.NumJaException || e.getClass() == IllegalArgumentException.class,
                "unclear error: " + e);
            return;
        }
        if (line.dtype.equals("text")) {
            assertEquals(line.text.replace("\\n", "\n"), operation.run(arrays, options).toString());
            return;
        }
        assertSame(toArray(line), operation.run(arrays, options));
    }

    public static void assertSame(ndarray expected, ndarray actual) {
        assertEquals(expected.dtype(), actual.dtype());
        assertArrayEquals(expected.shape(), actual.shape(),
            "shape " + Shapes.format(expected.shape()) + " but was " + Shapes.format(actual.shape()));
        if (!expected.dtype().isFloat()) {
            assertArrayEquals((long[]) expected.astype(np.int64).data, (long[]) actual.astype(np.int64).data);
            return;
        }
        // Allows only rounding differences.
        double tolerance = expected.dtype() == np.float32 ? 1e-6 : 1e-12;
        double[] e = expected.toDoubleArray();
        double[] a = actual.toDoubleArray();
        for (int i = 0; i < e.length; i++) {
            if (Double.isInfinite(e[i]) || Double.isNaN(e[i])) assertEquals(e[i], a[i]);
            else assertEquals(e[i], a[i], tolerance * Math.max(1, Math.abs(e[i])), "element " + i);
        }
    }

    static int[] ints(String text) {
        return text.isEmpty() ? new int[0] : Arrays.stream(text.split(",")).mapToInt(Integer::parseInt).toArray();
    }

    private static ndarray toArray(Line line) {
        ndarray result = new ndarray(DType.valueOf(line.dtype), line.shape);
        for (int i = 0; i < line.values.length; i++) {
            String value = line.values[i];
            if (result.dtype().isFloat()) result.writeDouble(i, parseDouble(value));
            else if (result.dtype() == np.bool) result.writeLong(i, value.equals("True") ? 1 : 0);
            else result.writeLong(i, Long.parseLong(value));
        }
        return result;
    }

    private static double parseDouble(String text) {
        switch (text) {
            case "nan": return Double.NaN;
            case "inf": return Double.POSITIVE_INFINITY;
            case "-inf": return Double.NEGATIVE_INFINITY;
            default: return Double.parseDouble(text);
        }
    }

    private static List<Line> read(String file) {
        try (BufferedReader in = new BufferedReader(new InputStreamReader(
                Expected.class.getResourceAsStream("/expected/" + file), StandardCharsets.UTF_8))) {
            return in.lines().map(Line::new).collect(Collectors.toList());
        } catch (IOException e) {
            throw new IllegalStateException(e);
        }
    }
}
