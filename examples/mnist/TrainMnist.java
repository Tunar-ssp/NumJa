package mnist;

import java.io.IOException;
import java.nio.file.Files;
import java.nio.file.Path;
import java.util.Random;
import numja.CoreJa;
import numja.ndarray;

public class TrainMnist {
    static final Path DATA_FOLDER = Path.of("data");
    static final Path MODEL_FOLDER = Path.of("Model");
    static final String MODEL_NAME = MODEL_FOLDER.resolve("mnist").toString();
    static final int HIDDEN_SIZE = 256;

    public static void main(String[] args) throws IOException {
        int epochs = 8;
        int batchSize = 32;
        double lr = 0.1;
        double lrDecay = 0.75;
        Random rand = new Random(42);

        MnistData train = MnistData.loadTrain(DATA_FOLDER);
        CoreJa model = new CoreJa(MnistData.PIXELS, HIDDEN_SIZE, MnistData.CLASSES, rand);
        System.out.println("Training on " + train.size() + " images");

        long start = System.nanoTime();
        for (int epoch = 1; epoch <= epochs; epoch++) {
            long epochStart = System.nanoTime();
            double loss = trainOneEpoch(model, train, batchSize, lr, rand);
            System.out.printf("Epoch %d | average loss %.4f | learning rate %.5f | %.1f s%n",
                epoch, loss, lr, (System.nanoTime() - epochStart) / 1e9);
            lr *= lrDecay;
        }
        System.out.printf("Total training time: %.1f s%n", (System.nanoTime() - start) / 1e9);

        Files.createDirectories(MODEL_FOLDER);
        model.save(MODEL_NAME);
        System.out.println("Saved the weights in " + MODEL_FOLDER);
    }

    // Shows every image to the network once, in random order. Returns the average loss.
    static double trainOneEpoch(CoreJa model, MnistData data, int batchSize, double lr, Random rand) {
        int[] order = data.indexes();
        shuffle(order, rand);

        double totalLoss = 0;
        for (int start = 0; start < order.length; start += batchSize) {
            int end = Math.min(start + batchSize, order.length);
            ndarray images = data.images(order, start, end);
            ndarray targets = data.targets(order, start, end);

            ndarray probabilities = model.forward(images);
            totalLoss += model.calculateLoss(probabilities, targets) * (end - start);
            model.backward(probabilities.subtract(targets));
            model.step(lr);
        }
        return totalLoss / order.length;
    }

    // Fisher-Yates: swap each item with a random one at or before it.
    private static void shuffle(int[] items, Random rand) {
        for (int i = items.length - 1; i > 0; i--) {
            int j = rand.nextInt(i + 1);
            int temp = items[i];
            items[i] = items[j];
            items[j] = temp;
        }
    }
}
