package mnist;

import java.io.IOException;
import java.nio.file.Path;
import numja.nn.Adam;
import numja.nn.CoreJa;
import numja.nn.Dataset;
import numja.nn.Dense;
import numja.nn.Dropout;
import numja.nn.Optimizer;
import numja.nn.ReLU;
import numja.nn.Sequential;
import numja.np;

public class TrainMnist {
    static final Path DATA_FOLDER = Path.of("data");
    static final Path MODEL_FOLDER = Path.of("Model", "mnist");

    static CoreJa newModel() {
        return new CoreJa(new Sequential(
            new Dense(MnistData.PIXELS, 256),
            new ReLU(),
            new Dropout(0.2),
            Dense.xavier(256, MnistData.CLASSES)));
    }

    public static void main(String[] args) throws IOException {
        int epochs = 15;
        int batchSize = 128;
        double learningRateDecay = 0.8;
        np.random.seed(42);

        // 5,000 training images are only used to check the progress. The test set stays untouched.
        Dataset[] parts = MnistData.loadTrain(DATA_FOLDER).split(5000, np.random);
        Dataset training = parts[0];
        Dataset validation = parts[1];
        System.out.println("Training on " + training.size() + " images, checking on " + validation.size());

        CoreJa model = newModel();
        Optimizer optimizer = new Adam(0.002);
        long start = System.nanoTime();
        for (int epoch = 1; epoch <= epochs; epoch++) {
            long epochStart = System.nanoTime();
            double loss = model.trainEpoch(training, batchSize, optimizer);
            double seconds = (System.nanoTime() - epochStart) / 1e9;
            System.out.printf("Epoch %2d | loss %.4f | validation accuracy %.2f%% | %.1f s%n",
                epoch, loss, model.accuracy(validation) * 100, seconds);
            optimizer.learningRate *= learningRateDecay;
        }
        System.out.printf("Total training time: %.1f s%n", (System.nanoTime() - start) / 1e9);

        model.save(MODEL_FOLDER);
        System.out.println("Saved the weights in " + MODEL_FOLDER);
    }
}
