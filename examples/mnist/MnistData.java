package mnist;

import java.io.BufferedInputStream;
import java.io.DataInputStream;
import java.io.IOException;
import java.io.InputStream;
import java.net.URL;
import java.nio.file.Files;
import java.nio.file.Path;
import java.nio.file.StandardCopyOption;
import java.util.zip.GZIPInputStream;
import numja.ndarray;
import numja.nn.Dataset;
import numja.np;

// Reads the original MNIST files (gzipped "IDX" format).
public class MnistData {
    public static final int PIXELS = 28 * 28;
    public static final int CLASSES = 10;

    private static final String SOURCE = "https://storage.googleapis.com/cvdf-datasets/mnist/";

    private MnistData() {}

    // The 60,000 images used for training.
    public static Dataset loadTrain(Path folder) throws IOException {
        return load(folder, "train-images-idx3-ubyte.gz", "train-labels-idx1-ubyte.gz");
    }

    // The 10,000 images the network never sees during training.
    public static Dataset loadTest(Path folder) throws IOException {
        return load(folder, "t10k-images-idx3-ubyte.gz", "t10k-labels-idx1-ubyte.gz");
    }

    // x: (n, 784) float32 with values from 0 to 1.   y: (n,) int64 with the digits.
    private static Dataset load(Path folder, String imagesName, String labelsName) throws IOException {
        return new Dataset(readImages(downloadIfMissing(folder, imagesName)),
            readLabels(downloadIfMissing(folder, labelsName)));
    }

    private static Path downloadIfMissing(Path folder, String name) throws IOException {
        Path file = folder.resolve(name);
        if (Files.exists(file)) return file;

        Files.createDirectories(folder);
        System.out.println("Downloading " + SOURCE + name);
        // Download to a temporary name first, so a broken download is never used.
        Path partial = folder.resolve(name + ".part");
        try (InputStream in = new URL(SOURCE + name).openStream()) {
            Files.copy(in, partial, StandardCopyOption.REPLACE_EXISTING);
        }
        return Files.move(partial, file, StandardCopyOption.REPLACE_EXISTING);
    }

    private static ndarray readImages(Path file) throws IOException {
        try (DataInputStream in = open(file)) {
            // An IDX file starts with a number that says what is inside: 2051 for images, 2049 for labels.
            checkType(file, in.readInt(), 2051);
            int count = in.readInt();
            int pixels = in.readInt() * in.readInt();
            if (pixels != PIXELS) {
                throw new IOException(file + " has " + pixels + " pixels per image, expected " + PIXELS);
            }
            float[] values = new float[count * PIXELS];
            byte[] image = new byte[PIXELS];
            for (int i = 0; i < count; i++) {
                in.readFully(image);
                for (int p = 0; p < PIXELS; p++) {
                    // Java bytes go from -128 to 127. "& 0xFF" turns them back into 0 to 255.
                    values[i * PIXELS + p] = (image[p] & 0xFF) / 255f;
                }
            }
            return np.array(values).reshape(count, PIXELS);
        }
    }

    private static ndarray readLabels(Path file) throws IOException {
        try (DataInputStream in = open(file)) {
            checkType(file, in.readInt(), 2049);
            byte[] bytes = new byte[in.readInt()];
            in.readFully(bytes);
            long[] labels = new long[bytes.length];
            for (int i = 0; i < labels.length; i++) {
                labels[i] = bytes[i];
            }
            return np.array(labels);
        }
    }

    private static DataInputStream open(Path file) throws IOException {
        return new DataInputStream(new BufferedInputStream(new GZIPInputStream(Files.newInputStream(file))));
    }

    private static void checkType(Path file, int actual, int expected) throws IOException {
        if (actual != expected) {
            throw new IOException(file + " is not the expected MNIST file (type " + actual + ", expected " + expected + ")");
        }
    }
}
