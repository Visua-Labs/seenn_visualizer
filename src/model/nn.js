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

async function train(model, onIteration) {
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
        trainBatchCount++;
        console.log(
            `Training... (${(trainBatchCount / totalNumBatches * 100).toFixed(1)}%` +
            ` complete). To stop training, refresh or close page.`);
        
        /*
        ui.logStatus(
            `Training... (` +
            `${(trainBatchCount / totalNumBatches * 100).toFixed(1)}%` +
            ` complete). To stop training, refresh or close page.`);
        ui.plotLoss(trainBatchCount, logs.loss, 'train');
        ui.plotAccuracy(trainBatchCount, logs.acc, 'train');
        */
        if (onIteration && batch % 10 === 0) {
          onIteration('onBatchEnd', batch, logs);
        }
        await tf.nextFrame();
      },
      onEpochEnd: async (epoch, logs) => {
        valAcc = logs.val_acc;
        console.log(`Epoch ${epoch + 1} complete. Validation loss: ${logs.val_loss}. Validation accuracy: ${valAcc}`);
        /*
        ui.plotLoss(trainBatchCount, logs.val_loss, 'validation');
        ui.plotAccuracy(trainBatchCount, logs.val_acc, 'validation');
        */
        if (onIteration) {
          onIteration('onEpochEnd', epoch, logs);
        }
        await tf.nextFrame();
      }
    }
  });

  const testResult = model.evaluate(testData.xs, testData.labels);
  const testAccPercent = testResult[1].dataSync()[0] * 100;
  const finalValAccPercent = valAcc * 100;

  // document.getElementById('micro-out-div').innerText =
  //     testAccPercent;
  /*ui.logStatus(
      `Final validation accuracy: ${finalValAccPercent.toFixed(1)}%; ` +
      `Final test accuracy: ${testAccPercent.toFixed(1)}%`);
  */
}

// async function showPredictions(model) {
//   const testExamples = 100;
//   const examples = data.getTestData(testExamples);

//   // Code wrapped in a tf.tidy() function callback will have their tensors freed
//   // from GPU memory after execution without having to call dispose().
//   // The tf.tidy callback runs synchronously.
//   tf.tidy(() => {
//     const output = model.predict(examples.xs);
//     const axis = 1;
//     const labels = Array.from(examples.labels.argMax(axis).dataSync());
//     const predictions = Array.from(output.argMax(axis).dataSync());

//     ui.showTestResults(examples, predictions, labels);
//   });
//}

function createModel() {
  const model = createConvModel();
  return model;
}

let data;
async function load() {
  data = new MnistData();
  await data.load();
}

// This is our main function. It loads the MNIST data, trains the model, and
// then shows what the model predicted on unseen test data.
// ui.setTrainButtonCallback(async () => {
//   ui.logStatus('Loading MNIST data...');
//   await load();

//   ui.logStatus('Creating model...');
//   const model = createModel();
//   model.summary();

//   ui.logStatus('Starting model training...');
//   await train(model, () => showPredictions(model));
// });
export async function startTraining() {
  await tf.ready();
  console.log(tf.getBackend())
  console.log('Loading MNIST data...');
  await load();

  console.log('Creating model...');
  const model = createModel();
  model.summary();

  console.log('Starting model training...'); 
  //await train(model, () => showPredictions(model));
  await train(model);
}