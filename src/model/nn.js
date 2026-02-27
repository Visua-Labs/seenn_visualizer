import * as tf from '@tensorflow/tfjs';

import {IMAGE_H, IMAGE_W, MnistData} from './data';

function createConvModel() {
  const model = tf.sequential();
  model.add(tf.layers.conv2d({
    inputShape: [IMAGE_H, IMAGE_W, 1],
    kernelSize: 3,
    filters: 16,
    activation: 'relu'
  }));
  model.add(tf.layers.maxPooling2d({poolSize: 2, strides: 2}));
  model.add(tf.layers.conv2d({kernelSize: 3, filters: 32, activation: 'relu'}));
  model.add(tf.layers.maxPooling2d({poolSize: 2, strides: 2}));
  model.add(tf.layers.flatten({}));
  model.add(tf.layers.dense({units: 64, activation: 'relu'}));
  model.add(tf.layers.dense({units: 10, activation: 'softmax'}));
  return model;
}
// States that are monitored inside nn.js because the ones in app.tsx are not accessible 
let resumeTraining = null;
let isPaused = false;
let trainingStopped = false;

/*
Functions that update the monitored states from the app.tsx
*/
export function setStopped(value) {
  trainingStopped = value;
}

export function setPaused(value) {
  isPaused = value;
}

/* 
A function that returns a promise that resolves when resolve() is called.
Since resumeTraining is set to the resolve function of the promise, 
calling resumeTraining() will resolve the promise as well
*/
export function waitForResume() {
  return new Promise((resolve) => {
    resumeTraining = resolve;
  });
}

/* 
A function that calls resumeTraining() if it is not null. This is true when
waitForResume() has been called and training is paused. After calling resumeTraining(), 
the promise in waitForResume() will resolve and the training process will continue.
resumeTraining is then set to null to indicate that training is no longer paused.
*/
export function resume() {
  if (resumeTraining) {
    resumeTraining();
    resumeTraining = null;
  }
}


async function train(model, onBatchUpdate, onEpochUpdate, states) {
  console.log('Training model...'); 
  //ui.logStatus('Training model...');
  const optimizer = 'rmsprop';
  model.compile({
    optimizer,
    loss: 'categoricalCrossentropy',
    metrics: ['accuracy'],
  });

  const batchSize = 320;
  const validationSplit = 0.15;
  const trainEpochs = 10;
  // We'll keep a buffer of loss and accuracy values over time.
  let trainBatchCount = 0;

  const trainData = data.getTrainData();
  const testData = data.getTestData();

  const totalNumBatches =
      Math.ceil(trainData.xs.shape[0] * (1 - validationSplit) / batchSize) *
      trainEpochs;

  // During the long-running fit() call for model training, we include
  // callbacks, so that we can plot the loss and accuracy values in the page
  // as the training progresses.
  let valAcc;
  await model.fit(trainData.xs, trainData.labels, {
    batchSize,
    validationSplit,
    epochs: trainEpochs,
    callbacks: {
      onBatchEnd: async (batch, logs) => {
        // Check if training has been stopped, meaning it was started but is not active
        if (trainingStopped === true) {
          model.stopTraining = true;
          console.log('Training stopped.');
          return;
        }
        // If training is inactive wait for a resume signal to continue
        if (isPaused) {
          await waitForResume();
        }

        trainBatchCount++;
        console.log(
            `Training... (${(trainBatchCount / totalNumBatches * 100).toFixed(1)}%` +
            ` complete). To stop training, refresh or close page.`);

        if (onBatchUpdate && batch % 10 === 0) {
          onBatchUpdate(trainBatchCount, logs.loss, logs.acc);
        }
        await tf.nextFrame();
      },
      onEpochEnd: async (epoch, logs) => {
        valAcc = logs.val_acc;
        console.log(`Epoch ${epoch + 1} complete. Validation loss: ${logs.val_loss}. Validation accuracy: ${valAcc}`);

        if (onEpochUpdate) {
          onEpochUpdate(epoch+1, logs.val_loss);
        }
        await tf.nextFrame();
      }
    }
  });

  const testResult = model.evaluate(testData.xs, testData.labels);
  const testAccPercent = testResult[1].dataSync()[0] * 100;
  const finalValAccPercent = valAcc * 100;

}

function createModel() {
  const model = createConvModel();
  return model;
}

let data;
async function load() {
  data = new MnistData();
  await data.load();
}

// This is our main function. It loads the MNIST data, trains the model and plots the loss and accuracy values in the page as the training progresses.
export async function startTraining(onBatchUpdate, onEpochUpdate) {
  trainingStopped = false;
  isPaused = false;
  resumeTraining = null;

  await tf.ready();
  console.log(tf.getBackend())
  console.log('Loading MNIST data...');
  await load();

  console.log('Creating model...');
  const model = createModel();
  model.summary();

  console.log('Starting model training...'); 
  await train(model, onBatchUpdate, onEpochUpdate);
}