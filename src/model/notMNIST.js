import * as tf from '@tensorflow/tfjs';

// Defining helper variables to extract and split images properly
export const IMAGE_H = 28;
export const IMAGE_W = 28;
const IMAGE_CHANNELS = 1;
const IMAGE_SIZE = IMAGE_H * IMAGE_W * IMAGE_CHANNELS;
const NUM_CLASSES = 10;
const NUM_TRAIN_ELEMENTS = 18224; 
const NUM_TEST_ELEMENTS = 500;
const NUM_DATASET_ELEMENTS = NUM_TRAIN_ELEMENTS + NUM_TEST_ELEMENTS;

const NOT_MNIST_IMAGES_PATH = '/notMNIST_small/images.bin';
const NOT_MNIST_LABELS_PATH = '/notMNIST_small/labels.bin';

export const NOT_MNIST_LABELS = [
  'A', 'B', 'C', 'D', 'E', 
  'F', 'G', 'H', 'I', 'J'
]

/*
  A class that fetches the notMNIST datasets in bytes and provides data as TensorFlow Tensors
*/
export class NotMNISTData {
  // Empty constructor
  constructor() {}

  // Method that loads the notMNIST data and splits them into train/test sets
  async load() {
    
    const imageRequest = fetch(NOT_MNIST_IMAGES_PATH);
    const labelsRequest = fetch(NOT_MNIST_LABELS_PATH)
    
    const [imgResponse, labelsResponse] = await Promise.all([
      imageRequest,
      labelsRequest
    ]);
    const [imgBuffer, labelsBuffer] = await Promise.all([
      imgResponse.arrayBuffer(),
      labelsResponse.arrayBuffer(),
    ]);

    this.datasetImages = new Float32Array(imgBuffer);

    const labels = new Uint8Array(NUM_DATASET_ELEMENTS * NUM_CLASSES);
    const labelsArray = new Uint8Array(labelsBuffer);

    labelsArray.forEach((l, i) => {
      labels[i * NUM_CLASSES + l] = 1;
    });
    this.datasetLabels = labels;

    // Slice into train / test sets
    this.trainImages = this.datasetImages.slice(0, IMAGE_SIZE * NUM_TRAIN_ELEMENTS);
    console.log(this.trainImages)
    this.testImages = this.datasetImages.slice(IMAGE_SIZE * NUM_TRAIN_ELEMENTS);

    this.trainLabels = this.datasetLabels.slice(0, NUM_CLASSES * NUM_TRAIN_ELEMENTS);
    this.testLabels = this.datasetLabels.slice(NUM_CLASSES * NUM_TRAIN_ELEMENTS);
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
}