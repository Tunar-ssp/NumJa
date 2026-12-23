package numja.nn;

import java.io.IOException;
import java.nio.charset.StandardCharsets;
import java.nio.file.Files;
import java.nio.file.Path;
import java.util.Arrays;
import java.util.LinkedHashMap;
import java.util.Map;
import java.util.stream.Collectors;
import numja.exceptions.InvalidShapeException;
import numja.ndarray;
import numja.np;

// A classifier: a network of layers, together with the code to train, test, save and load it.
public class CoreJa {
    private static final int TEST_BATCH = 1000;

    public final Sequential network;
    private final SoftmaxCrossEntropy loss = new SoftmaxCrossEntropy();

    // The network must end with one score per class, without Softmax (see SoftmaxCrossEntropy).
    public CoreJa(Sequential network) {
        this.network = network;
    }

    // One hidden layer, like the first version of CoreJa.
    public CoreJa(int inputSize, int hiddenSize, int outputSize) {
        this(new Sequential(new Dense(inputSize, hiddenSize), new ReLU(), Dense.xavier(hiddenSize, outputSize)));
    }

    // Learns from one batch and returns its loss.
    public double trainBatch(Dataset batch, Optimizer optimizer) {
        double value = loss.forward(network.forward(batch.x, true), batch.y);
        network.backward(loss.backward());
        optimizer.step(network.parameters());
        return value;
    }

    // Shows every sample once, in random order. Returns the average loss.
    public double trainEpoch(Dataset data, int batchSize, Optimizer optimizer) {
        ndarray order = np.random.permutation(data.size());
        double total = 0;
        for (int start = 0; start < data.size(); start += batchSize) {
            Dataset batch = data.take(order.get(start + ":" + (start + batchSize)));
            total += trainBatch(batch, optimizer) * batch.size();
        }
        return total / data.size();
    }

    // The probability of every class, one row per sample.
    public ndarray probabilities(ndarray x) {
        return np.softmax(network.forward(x, false), -1);
    }

    // The most likely class of every sample.
    public ndarray predict(ndarray x) {
        int size = x.shape()[0];
        ndarray result = np.zeros(new int[] {size}, np.int64);
        // In parts, so that a big test set does not need a lot of memory at once.
        for (int start = 0; start < size; start += TEST_BATCH) {
            String rows = start + ":" + (start + TEST_BATCH);
            result.set(rows, network.forward(x.get(rows), false).argmax(1));
        }
        return result;
    }

    // The part of the samples that is predicted correctly, from 0 to 1.
    public double accuracy(Dataset data) {
        return predict(data.x).eq(data.y).mean().item();
    }

    // Row = correct class, column = predicted class.
    public static ndarray confusionMatrix(ndarray labels, ndarray predictions, int classes) {
        ndarray counts = np.zeros(new int[] {classes, classes}, np.int64);
        for (int i = 0; i < labels.size(); i++) {
            int row = (int) labels.getLong(i);
            int column = (int) predictions.getLong(i);
            counts.set(row, column, counts.get(row, column) + 1);
        }
        return counts;
    }

    //---------------------------Saving----------------------

    // W1, b1, W2, b2 ...: the name of the parameter and which one of that name it is.
    private Map<String, Parameter> namedParameters() {
        Map<String, Integer> counts = new LinkedHashMap<>();
        Map<String, Parameter> named = new LinkedHashMap<>();
        for (Parameter p : network.parameters()) {
            int number = counts.merge(p.name, 1, Integer::sum);
            named.put(p.name + number, p);
        }
        return named;
    }

    // One .npy file per parameter, so NumPy can read the weights too.
    public void save(Path folder) throws IOException {
        Files.createDirectories(folder);
        for (Map.Entry<String, Parameter> entry : namedParameters().entrySet()) {
            np.save(folder.resolve(entry.getKey() + ".npy").toString(), entry.getValue().value);
        }
    }

    public void load(Path folder) throws IOException {
        // Check all files before changing the network, so a failed load leaves it as it was.
        Map<Parameter, ndarray> loaded = new LinkedHashMap<>();
        for (Map.Entry<String, Parameter> entry : namedParameters().entrySet()) {
            ndarray value = np.load(folder.resolve(entry.getKey() + ".npy").toString());
            int[] needed = entry.getValue().value.shape();
            if (!Arrays.equals(value.shape(), needed)) {
                throw new InvalidShapeException(entry.getKey() + ".npy has shape " + Arrays.toString(value.shape())
                    + " but this network needs " + Arrays.toString(needed));
            }
            loaded.put(entry.getValue(), value);
        }
        loaded.forEach((parameter, value) -> parameter.value = value);
    }

    // All parameters in one file for the web page: {"W1":[[...]],"b1":[[...]], ...}
    public void exportToJSON(Path file) throws IOException {
        String json = namedParameters().entrySet().stream()
            .map(entry -> "\"" + entry.getKey() + "\":" + matrixToJSON(entry.getValue().value))
            .collect(Collectors.joining(",", "{", "}"));
        Files.write(file, json.getBytes(StandardCharsets.UTF_8));
    }

    private static String matrixToJSON(ndarray matrix) {
        StringBuilder sb = new StringBuilder("[");
        for (int i = 0; i < matrix.shape()[0]; i++) {
            sb.append(i == 0 ? "[" : ",[");
            for (int j = 0; j < matrix.shape()[1]; j++) {
                if (j > 0) sb.append(",");
                double value = matrix.get(i, j);
                // A float32 needs fewer digits.
                sb.append(matrix.dtype() == np.float32 ? Float.toString((float) value) : Double.toString(value));
            }
            sb.append("]");
        }
        return sb.append("]").toString();
    }
}
