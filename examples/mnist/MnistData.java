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
import numja.np;

// Reads the original MNIST files (gzipped "IDX" format).
public class MnistData {
    public static final int PIXELS = 28 * 28;
    public static final int CLASSES = 10;

    private static final String SOURCE = "https://storage.googleapis.com/cvdf-datasets/mnist/";

    // Kept as bytes: 60,000 images take 47 MB this way, and 376 MB as doubles.
    private final byte[][] images;
    private final byte[] labels;

    private MnistData(byte[][] images, byte[] labels) {
        this.images = images;
        this.labels = labels;
    }

    // The 60,000 images used for training.
    public static MnistData loadTrain(Path folder) throws IOException {
        return load(folder, "train-images-idx3-ubyte.gz", "train-labels-idx1-ubyte.gz");
    }

    // The 10,000 images the network never sees during training.
    public static MnistData loadTest(Path folder) throws IOException {
        return load(folder, "t10k-images-idx3-ubyte.gz", "t10k-labels-idx1-ubyte.gz");
    }

    public int size() {
        return labels.length;
    }

    public int label(int index) {
        return labels[index];
    }

    // Images indexes[start..end) as an (n, 784) array with values from 0 to 1.
    public ndarray images(int[] indexes, int start, int end) {
        ndarray result = np.zeros(end - start, PIXELS);
        for (int i = start; i < end; i++) {
            byte[] image = images[indexes[i]];
            for (int p = 0; p < PIXELS; p++) {
                // Java bytes go from -128 to 127. "& 0xFF" turns them back into 0 to 255.
                result.set(i - start, p, (image[p] & 0xFF) / 255.0);
            }
        }
        return result;
    }

    // Labels as an (n, 10) array: a 1 in the column of the correct digit, 0 everywhere else.
    public ndarray targets(int[] indexes, int start, int end) {
        ndarray result = np.zeros(end - start, CLASSES);
        for (int i = start; i < end; i++) {
            result.set(i - start, labels[indexes[i]], 1.0);
        }
        return result;
    }

    // {0, 1, 2, ..., size-1}
    public int[] indexes() {
        int[] indexes = new int[size()];
        for (int i = 0; i < indexes.length; i++) {
            indexes[i] = i;
        }
        return indexes;
    }

    private static MnistData load(Path folder, String imagesName, String labelsName) throws IOException {
        byte[][] images = readImages(downloadIfMissing(folder, imagesName));
        byte[] labels = readLabels(downloadIfMissing(folder, labelsName));
        if (images.length != labels.length) {
            throw new IOException(imagesName + " has " + images.length + " images but "
                + labelsName + " has " + labels.length + " labels");
        }
        return new MnistData(images, labels);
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

    private static byte[][] readImages(Path file) throws IOException {
        try (DataInputStream in = open(file)) {
            // An IDX file starts with a number that says what is inside: 2051 for images, 2049 for labels.
            checkType(file, in.readInt(), 2051);
            int count = in.readInt();
            int pixels = in.readInt() * in.readInt();
            if (pixels != PIXELS) {
                throw new IOException(file + " has " + pixels + " pixels per image, expected " + PIXELS);
            }
            byte[][] images = new byte[count][PIXELS];
            for (byte[] image : images) {
                in.readFully(image);
            }
            return images;
        }
    }

    private static byte[] readLabels(Path file) throws IOException {
        try (DataInputStream in = open(file)) {
            checkType(file, in.readInt(), 2049);
            byte[] labels = new byte[in.readInt()];
            in.readFully(labels);
            return labels;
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
