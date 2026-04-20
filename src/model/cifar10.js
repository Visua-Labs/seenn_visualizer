import * as tf from '@tensorflow/tfjs';

// Defining helper variables to extract and split images properly
export const IMAGE_H = 32;
export const IMAGE_W = 32;
const IMAGE_CHANNELS = 3;
const IMAGE_SIZE = IMAGE_H * IMAGE_W * IMAGE_CHANNELS; // 3072
const NUM_CLASSES = 10;
const RECORD_SIZE = 1 + IMAGE_SIZE; // 3073
const NUM_TRAIN_ELEMENTS = 59500;
const NUM_TEST_ELEMENTS = 500;
const NUM_DATASET_ELEMENTS = NUM_TRAIN_ELEMENTS + NUM_TEST_ELEMENTS;

const CIFAR_TRAIN_PATHS = [
  '/cifar-10-batches-bin/data_batch_1.bin',
  '/cifar-10-batches-bin/data_batch_2.bin',
  '/cifar-10-batches-bin/data_batch_3.bin',
  '/cifar-10-batches-bin/data_batch_4.bin',
  '/cifar-10-batches-bin/data_batch_5.bin',
];
const CIFAR_TEST_PATH = '/cifar-10-batches-bin/test_batch.bin';

export const CIFAR_LABELS = [
  "airplane", "automobile", "bird", "cat", "deer",
  "dog", "frog", "horse", "ship", "truck"
]

/*
  A class that fetches the CIFAR-10 datasets in bytes and provides data as TensorFlow Tensors
*/
export class CifarData {
  // Empty constructor
  constructor() {}

  // Method that loads the CIFAR-10 data and splits them into train/test sets
  async load() {
    // Fetch all 6 binary files in parallel
    // Resolves when all promises are resolved
    // Order of the responses corresponds to order of the promises
    const responses = await Promise.all([
      ...CIFAR_TRAIN_PATHS.map(p => fetch(p)),
      fetch(CIFAR_TEST_PATH),
    ]);

    // Get the response wrappers of the files and read them as binary
    const buffers = await Promise.all(responses.map(r => r.arrayBuffer()));

    // Compute the total number of bytes needed to store the data
    const totalBytes = buffers.reduce((sum, b) => sum + b.byteLength, 0);

    // Create an uint8 array to store all the data in bytes
    const raw = new Uint8Array(totalBytes);

    // Iteratively populate the raw data array with data from each file
    let offset = 0;
    for (const buf of buffers) {
      raw.set(new Uint8Array(buf), offset);
      offset += buf.byteLength;
    }

    // Allocate output arrays
    const images = new Float32Array(NUM_DATASET_ELEMENTS * IMAGE_SIZE);
    const labels = new Uint8Array(NUM_DATASET_ELEMENTS * NUM_CLASSES);

    // Parse each record: 1 label byte + 3072 pixel bytes (planar: 1024 R, 1024 G, 1024 B)
    // Reorder from planar to interleaved ([R, G, B], [R, G, B], ...) as TensorFlow.js expects
    for (let i = 0; i < NUM_DATASET_ELEMENTS; i++) {
      const recordOffset = i * RECORD_SIZE;

      // One-hot encode the label
      const label = raw[recordOffset];
      labels[i * NUM_CLASSES + label] = 1;

      // Reorder channels: planar → interleaved
      for (let px = 0; px < IMAGE_H * IMAGE_W; px++) {
        images[i * IMAGE_SIZE + px * 3] = raw[recordOffset + 1 + px] / 255; // R
        images[i * IMAGE_SIZE + px * 3 + 1] = raw[recordOffset + 1 + px + 1024] / 255; // G
        images[i * IMAGE_SIZE + px * 3 + 2] = raw[recordOffset + 1 + px + 2048] / 255; // B
      }
    }

    // Slice into train / test sets
    this.trainImages = images.slice(0, IMAGE_SIZE * NUM_TRAIN_ELEMENTS);
    this.testImages  = images.slice(IMAGE_SIZE * NUM_TRAIN_ELEMENTS);

    this.trainLabels = labels.slice(0, NUM_CLASSES * NUM_TRAIN_ELEMENTS);
    this.testLabels  = labels.slice(NUM_CLASSES * NUM_TRAIN_ELEMENTS);
  }

  // Get all training data as a data tensor and a labels tensor. It returns a datatensor of shape [numTrainExamples, 32, 32, 3] and a labels tensor of shape [numTrainExamples, 10]
  getTrainData() {
    const xs = tf.tensor4d(
      this.trainImages,
      [this.trainImages.length / IMAGE_SIZE, IMAGE_H, IMAGE_W, IMAGE_CHANNELS]
    );
    const labels = tf.tensor2d(
      this.trainLabels,
      [this.trainLabels.length / NUM_CLASSES, NUM_CLASSES]
    );
    return { xs, labels };
  }

  // Get all test data as a data tensor and a labels tensor. It returns a datatensor of shape [numTestExamples, 32, 32, 3] and a labels tensor of shape [numTrainExamples, 10]
  getTestData() {
    const xs = tf.tensor4d(
      this.testImages,
      [this.testImages.length / IMAGE_SIZE, IMAGE_H, IMAGE_W, IMAGE_CHANNELS]
    );
    const labels = tf.tensor2d(
      this.testLabels,
      [this.testLabels.length / NUM_CLASSES, NUM_CLASSES]
    );
    return { xs, labels };
  }

  // The function to get the training dataset and apply the augmentation to each image. It returns a tf.data.Dataset object that loads batches of augmented images and their corresponding labels.
  getTrainDataset(batchSize = 128) {
    const { xs, labels } = this.getTrainData();

    const xsDataset = tf.data.array(xs.unstack());
    const labelsDataset = tf.data.array(labels.unstack());

    return tf.data.zip({xs: xsDataset, ys: labelsDataset})
      .shuffle(1000)
      .batch(batchSize)
      .prefetch(1);
  }

  // The function to get the test dataset.
  getTestDataset(batchSize = 128) {
    const { xs, labels } = this.getTestData();

    const xsDataset = tf.data.array(xs.unstack());
    const labelsDataset = tf.data.array(labels.unstack());

    return tf.data.zip({xs: xsDataset, ys: labelsDataset})
      .shuffle(1000)
      .batch(batchSize)
      .prefetch(1);
  }
}