package numja.nn;

import java.io.IOException;
import java.nio.file.Files;
import java.nio.file.Path;
import java.util.Arrays;
import java.util.LinkedHashMap;
import java.util.Map;
import numja.exceptions.InvalidShapeException;
import numja.ndarray;
import numja.np;

public class CoreJa {
    private static final int TEST_BATCH = 1000;

    public final Sequential network;
    private final SoftmaxCrossEntropy loss = new SoftmaxCrossEntropy();

    //Do not put Softmax at the end, the loss already has it
    public CoreJa(Sequential network) {
        this.network = network;
    }

    public CoreJa(int inputSize, int hiddenSize, int outputSize) {
        this(new Sequential(new Dense(inputSize, hiddenSize), new ReLU(), Dense.xavier(hiddenSize, outputSize)));
    }

    public double trainBatch(Dataset batch, Optimizer optimizer) {
        double value = loss.forward(network.forward(batch.x, true), batch.y);
        network.backward(loss.backward());
        optimizer.step(network.parameters());
        return value;
    }

    public double trainEpoch(Dataset data, int batchSize, Optimizer optimizer) {
        ndarray order = np.random.permutation(data.size());
        double total = 0;
        for (int start = 0; start < data.size(); start += batchSize) {
            Dataset batch = data.take(order.get(start + ":" + (start + batchSize)));
            total += trainBatch(batch, optimizer) * batch.size();
        }
        return total / data.size();
    }

    public ndarray probabilities(ndarray x) {
        return np.softmax(network.forward(x, false), -1);
    }

    public ndarray predict(ndarray x) {
        int size = x.shape()[0];
        ndarray result = np.zeros(new int[] {size}, np.int64);
        for (int start = 0; start < size; start += TEST_BATCH) {
            String rows = start + ":" + (start + TEST_BATCH);
            result.set(rows, network.forward(x.get(rows), false).argmax(1));
        }
        return result;
    }

    public double accuracy(Dataset data) {
        return predict(data.x).eq(data.y).mean().item();
    }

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

    private Map<String, Parameter> namedParameters() {
        Map<String, Integer> counts = new LinkedHashMap<>();
        Map<String, Parameter> named = new LinkedHashMap<>();
        for (Parameter p : network.parameters()) {
            int number = counts.merge(p.name, 1, Integer::sum);
            named.put(p.name + number, p);
        }
        return named;
    }

    //.npy files, so the web page and Python can read them too
    public void save(Path folder) throws IOException {
        Files.createDirectories(folder);
        for (Map.Entry<String, Parameter> entry : namedParameters().entrySet()) {
            np.save(folder.resolve(entry.getKey() + ".npy").toString(), entry.getValue().value);
        }
    }

    public void load(Path folder) throws IOException {
        //Check everything first, so a failed load does not break the model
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
}
