import * as tf from '@tensorflow/tfjs';

// Defining helper variables to extract and split images properly
export const IMAGE_H = 32;
export const IMAGE_W = 32;
const IMAGE_CHANNELS = 3;
const IMAGE_SIZE = IMAGE_H * IMAGE_W * IMAGE_CHANNELS; // 3072
const NUM_CLASSES = 10;
const RECORD_SIZE = 1 + IMAGE_SIZE; // 3073
const NUM_TRAIN_ELEMENTS_FULL = 59500;
const NUM_TEST_ELEMENTS = 500;
const NUM_DATASET_ELEMENTS = NUM_TRAIN_ELEMENTS_FULL + NUM_TEST_ELEMENTS;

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
  async load(validationSplit = 0.1) {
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
    this.images = new Float32Array(NUM_DATASET_ELEMENTS * IMAGE_SIZE);
    this.labels = new Uint8Array(NUM_DATASET_ELEMENTS * NUM_CLASSES);

    // Parse each record: 1 label byte + 3072 pixel bytes (planar: 1024 R, 1024 G, 1024 B)
    // Reorder from planar to interleaved ([R, G, B], [R, G, B], ...) as TensorFlow.js expects
    for (let i = 0; i < NUM_DATASET_ELEMENTS; i++) {
      const recordOffset = i * RECORD_SIZE;

      // One-hot encode the label
      const label = raw[recordOffset];
      this.labels[i * NUM_CLASSES + label] = 1;

      // Reorder channels: planar → interleaved
      for (let px = 0; px < IMAGE_H * IMAGE_W; px++) {
        this.images[i * IMAGE_SIZE + px * 3] = raw[recordOffset + 1 + px] / 255; // R
        this.images[i * IMAGE_SIZE + px * 3 + 1] = raw[recordOffset + 1 + px + 1024] / 255; // G
        this.images[i * IMAGE_SIZE + px * 3 + 2] = raw[recordOffset + 1 + px + 2048] / 255; // B
      }
    }

    // Compute the number of val elements and test elements based on the validation split
    const numValElements = Math.floor(NUM_TRAIN_ELEMENTS_FULL * validationSplit);
    const numTrainElements = NUM_TRAIN_ELEMENTS_FULL - numValElements;

    // Create an array of indices from 0 to NUM_TRAIN_ELEMENTS_FULL - 1 to store the order of data points after shuffling.
    const indices = new Uint32Array(NUM_TRAIN_ELEMENTS_FULL);
    for (let i = 0; i < NUM_TRAIN_ELEMENTS_FULL; i++) {
      indices[i] = i;
    }

    // Shuffle indices of the train split
    for (let i = NUM_TRAIN_ELEMENTS_FULL - 1; i > 0; i--) {
      const j = Math.floor(Math.random() * (i + 1));
      [indices[i], indices[j]] = [indices[j], indices[i]];
    }

    // Create new arrays for train and validation sets
    this.trainImages = new Float32Array(numTrainElements * IMAGE_SIZE);
    this.trainLabels = new Uint8Array(numTrainElements * NUM_CLASSES);
    this.valImages = new Float32Array(numValElements * IMAGE_SIZE);
    this.valLabels = new Uint8Array(numValElements * NUM_CLASSES);

    // Populate the train and val sets with data corresponding to the shuffled indices
    // The first numTrainElements shuffled indices correspond to the train set, and the rest correspond to the val set
    for (let i = 0; i < NUM_TRAIN_ELEMENTS_FULL; i++) {
      const sourceIdx = indices[i];
      const isVal = i >= numTrainElements;

      // The new index of the given datapoint in the target data array (train or val)
      // Since the val set is filled after train set, we need to subtract numTrainElements from the index to get the correct index in the val arrays
      const targetIdx = isVal ? i - numTrainElements : i;
      
      // Get the target image and label arrays (train or val) based on the isVal boolean
      const targetImg = isVal ? this.valImages : this.trainImages;
      const targetLab = isVal ? this.valLabels : this.trainLabels;

      // Fill the target image and label arrays with data from the source dataset arrays based on the shuffled index
      targetImg.set(
        this.images.subarray(sourceIdx * IMAGE_SIZE, (sourceIdx + 1) * IMAGE_SIZE),
        targetIdx * IMAGE_SIZE
      );
      targetLab.set(
        this.labels.subarray(sourceIdx * NUM_CLASSES, (sourceIdx + 1) * NUM_CLASSES),
        targetIdx * NUM_CLASSES
      );
    }
    // Slice into test set
    this.testImages  = this.images.slice(IMAGE_SIZE * NUM_TRAIN_ELEMENTS_FULL);
    this.testLabels  = this.labels.slice(NUM_CLASSES * NUM_TRAIN_ELEMENTS_FULL);

    // The full raw dataset has now been split into train/val/test - release it rather than
    // holding both the full copy and the split copies (each of these is tens to hundreds of MB)
    this.images = null;
    this.labels = null;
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
    this._trainXs = xs;
    this._trainLabels = labels;
    // The raw arrays are now copied into the tensors above - release the redundant JS-heap copy
    this.trainImages = null;
    this.trainLabels = null;
    return { xs, labels };
  }

  // Get all validation data as a data tensor and a labels tensor. It returns a datatensor of shape [numValElements, 28, 28, 1] and a labels tensor of shape [numValElements, 10]
  getValData() {
    const xs = tf.tensor4d(
      this.valImages,
      [this.valImages.length / IMAGE_SIZE, IMAGE_H, IMAGE_W, IMAGE_CHANNELS]
    );
    const labels = tf.tensor2d(
      this.valLabels,
      [this.valLabels.length / NUM_CLASSES, NUM_CLASSES]
    );
    this._valXs = xs;
    this._valLabels = labels;
    this.valImages = null;
    this.valLabels = null;
    return {xs, labels};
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
    this._testXs = xs;
    this._testLabels = labels;
    this.testImages = null;
    this.testLabels = null;
    return { xs, labels };
  }

  // Disposes all full-dataset tensors created by getTrainData/getValData/getTestData
  dispose() {
    [this._trainXs, this._trainLabels, this._valXs, this._valLabels, this._testXs, this._testLabels]
      .forEach(t => t?.dispose());
    this._trainXs = this._trainLabels = this._valXs = this._valLabels = this._testXs = this._testLabels = null;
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

  // The function to get the validation dataset.
  getValDataset(batchSize = 128) {
    const { xs, labels } = this.getValData();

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