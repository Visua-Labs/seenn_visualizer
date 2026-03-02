import { useState } from "react";
import { LineChart, Line, XAxis, YAxis, Tooltip, ResponsiveContainer, Legend } from 'recharts';

// @ts-ignore
import { startTraining, resume, setPaused, setStopped } from "./model/nn.js";

import * as AppElements from "./app_elements.tsx";

export default function App() {
  // Defining CNN training control and tracking state variables
  const [trainingStarted, setTrainingStarted] = useState(false);
  const [trainingActive, setTrainingActive] = useState(false);
  const [trainingStopped, setTrainingStopped] = useState(false);
  const [trainLossData, setTrainLossData] = useState<{batch: number, loss: number}[]>([]);
  const [valLossData, setValLossData] = useState<{batch: number, valLoss: number}[]>([]);
  const [trainAccData, setTrainAccData] = useState<{batch: number, acc: number}[]>([]);
  const [valAccData, setValAccData] = useState<{batch: number, valAcc: number}[]>([]);

  // Assyncronous function to handle training when training button is clicked
  async function handleTrain() {
    setTrainingStopped(false);
    setTrainingStarted(true);
    setTrainingActive(true);

    setTrainLossData([]);
    setValLossData([]);
    setTrainAccData([]);
    setValAccData([]);

    // Getting slider values
    const getSlider = (key: string, fallback: number) =>
      sliders.find(s => s.key === key)?.value ?? fallback;

    const stride = getSlider("stride", 1);
    const padding = getSlider("padding", 0);
    const kernelSize = getSlider("kernel", 3);
    const conv1Filters = getSlider("filters1", 32);
    const conv2Filters = getSlider("filters2", 16);
    const rgb = dataset === "cifar-10" || dataset === "imagenet";


    // Start training process and wait (within the function) until it finishes
    await startTraining(
      (batch: number, loss: number, acc: number) => {
        setTrainLossData(prev => [...prev, { batch, loss }]);
        setTrainAccData(prev => [...prev, { batch, acc }]);
      },
      (batch: number, valLoss: number, valAcc: number) => {
        setValLossData(prev => [...prev, { batch, valLoss }]);
        setValAccData(prev => [...prev, { batch, valAcc }]);
      },
      rgb,
      stride,
      padding,
      kernelSize,
      conv1Filters,
      conv2Filters,
    );
    setTrainingStarted(false);
    setTrainingActive(false);
  };
  
  /*
  Dictates what happens when training is paused. Sets the training active state to false, paused state to true and signals the training process to pause through the nn module
  */
  async function pauseTraining(){
    setTrainingActive(false);
    setPaused(true);
  }

  /*
  Dictates what happens when training is resumed. Sets the training active state to true, paused state to false and signals the training process to resume through the nn module
  */
  async function resumeTraining(){
    setTrainingActive(true);
    setPaused(false);
    resume();
  }

  /*
  The function that handles toggling between play and pause states on play/pause button click
  */
  const handlePlayPause = () => {
    if (!trainingStarted) {
      handleTrain();      // first press: start
    } else if (trainingActive) {
      pauseTraining();    // currently running: pause
    } else {
      resumeTraining();   // paused: resume
    }
  };

  /*
  Dictates what happens when training is stopped. Sets the training stopped state to true, training active state to false and signals the training process to stop through the nn module. It also resets all the training and validation data to empty arrays to clear the graphs
  */
  async function stopTraining(){
    setTrainingStopped(true);
    setTrainingStarted(false);
    setTrainLossData([]);
    setValLossData([]);
    setTrainAccData([]);
    setValAccData([]);
    setStopped(true);
    resume();
  }

  // Defining the hyperparameter sliders
  const [sliders, setSliders] = useState<AppElements.SliderSpec[]>(
    [
      { key: "stride", label: "Stride", min: 1, max: 5, step: 1, value: 1 },
      { key: "padding", label: "Padding", min: 0, max: 4, step: 1, value: 1 },
      { key: "kernel", label: "Kernel Size", min: 2, max: 7, step: 1, value: 3 },
      { key: "filters1", label: "Conv. 1 Number of Filters", min: 8, max: 32, step: 8, value: 32 },
      { key: "filters2", label: "Conv. 2 Number of Filters", min: 8, max: 32, step: 4, value: 16 },
    ],
  );

  // Defining dataset selection state variable
  const [dataset, setDataset] = useState<AppElements.DatasetKey>("mnist");

  // Effectily building the app interfaces and interactions
  return (
    <div
      style={{
        minHeight: "100vh",
        background: "#111317",
        color: "white",
        fontFamily: 'ui-sans-serif, system-ui, -apple-system, Segoe UI, Roboto, Helvetica, Arial, "Apple Color Emoji", "Segoe UI Emoji"',
      }}
    >
      <div
        style={{
          margin: "0 auto",
          padding: "28px 18px 24px",
          display: "flex",
          flexDirection: "column",
          gap: 18,
        }}
      >
        {/* Title */}
        <div
          style={{
            textAlign: "center",
            marginTop: 6
          }}
        >
          <div
            style={{
              fontSize: 50,
              fontWeight: 800,
              letterSpacing: 0.5
            }}
          >
            CNN Visualizer
          </div>
        </div>

        {/* Control row */}
        <div
          style={{
            display: "flex",
            alignItems: "center",
            gap: 12,
            flexWrap: "wrap"
          }}
        >
          {/* Training button and epoch count */}
          <div
            style={{
              display: "flex",
              flexDirection: "column",
              alignItems: "center"
            }}
          >
            <div 
              style ={{
                display: "flex",
                flexDirection: "row", 
                gap: 10
              }}
            >
              <button
                onClick={handlePlayPause}
                style={{
                  width: 50,
                  height: 50,
                  padding: "10px 24px",
                  background: "#cd5ffc",
                  color: "white",
                  border: "none",
                  borderRadius: 15,
                  fontSize: 30,
                  position: "relative",
                }}
              >
                <span style={{
                  position: "absolute",
                  inset: 26,
                  display: "flex",
                  alignItems: "center",
                  justifyContent: "center",
                  fontSize: 18,
                  lineHeight: 1,
                }}>
                {trainingActive ? "\u00A0▌▌" : "▶︎"}
                </span>
              </button>

              {/* Restart button */}
              <button
                onClick={stopTraining}
                style={{
                  width: 50,
                  height: 50,
                  padding: "10px 24px",
                  background: "#cd5ffc",
                  color: "white",
                  border: "none",
                  borderRadius: 50,
                  fontSize: 30,
                  position: "relative",
                }}
              >
                <span style={{
                  position: "absolute",
                  inset: 0,
                  paddingLeft: "5px",
                  display: "flex",
                  alignItems: "start",
                  justifyContent: "center",
                  fontSize: 40,
                  lineHeight: 1,
                }}>
                ⟳
                </span>
              </button>
            </div>
            <span
              style={{
                marginTop: 5,
                fontSize: 16,
                color: "#ffffff"
              }}
            >
              Epoch {valLossData.length+1}
            </span>
          </div>

          {/* Hyperparameter sliders*/}
          <AppElements.SliderRow
            items={sliders}
            onChange={(key, newValue) => {
              setSliders(prev =>
                prev.map(s =>
                  s.key === key ? { ...s, value: newValue } : s
                )
              );
            }}
          />
        </div>

        {/* Main layout split in 15 / 45 / 40 */}
        <div
          style={{
            display: "grid",
            gridTemplateColumns: "15fr 45fr 40fr",
            gap: 16,
            alignItems: "start",
          }}
        >
          {/* Left column with dataset selection and custom input canvas */}
          <div style={{ display: "flex", flexDirection: "column", gap: 16 }}>
            <AppElements.SquarePanel title="Dataset" subtitle={
    <AppElements.InfoButton text="Choose a dataset to train your CNN on." />} height={313}>
              <div
                style={{
                  display: "grid",
                  gridTemplateColumns: "1fr 1fr",
                  gap: 12,
                  width: "100%",
                  height: "100%",
                }}
              >
                <AppElements.DatasetTile
                  label="MNIST"
                  imageSrc="/mnist.png"
                  selected={dataset === "mnist"}
                  onClick={() => setDataset("mnist")}
                />

                <AppElements.DatasetTile
                  label="Fashion-MNIST"
                  imageSrc="/fashion_mnist.png"
                  selected={dataset === "fashion-mnist"}
                  onClick={() => setDataset("fashion-mnist")}
                />
                <AppElements.DatasetTile
                  label="CIFAR-10"
                  imageSrc="/cifar10.png"
                  selected={dataset === "cifar-10"}
                  onClick={() => setDataset("cifar-10")}
                />
                <AppElements.DatasetTile
                  label="ImageNet"
                  imageSrc="/imagenet.png"
                  selected={dataset === "imagenet"}
                  onClick={() => setDataset("imagenet")}
                />
              </div>
            </AppElements.SquarePanel>

            <AppElements.SquarePanel title="Custom Input" subtitle="Draw your own input and see where it lands on the embedding space." height={287}>
              <AppElements.DrawCanvas size={240} brushSize={18} />
            </AppElements.SquarePanel>
          </div>

          {/* Activation panels stacked on top of each other */}
          <div
            style={{
              display: "flex",
              flexDirection: "column",
              gap: 17
            }}
          >
            {/* Activation maps panel */}
            <div
              style={{
                width: "97%",
                background: "rgba(255,255,255,0.035)",
                border: "1px solid rgba(255,255,255,0.06)",
                borderRadius: 16,
                padding: 12,
                display: "flex",
                flexDirection: "column",
                gap: 15
              }}
            >
              <div 
                style={{
                  display: "flex",
                  flexDirection: "column",
                  gap: 2
                }}
              >
                <div 
                  style={{ 
                    color: "rgba(255,255,255,0.9)", 
                    fontSize: 18, 
                    fontWeight: 600 
                  }}
                >
                  Activation Maps of Convolutional Layers
                </div>
                <div 
                  style={{ 
                    color: "rgba(255,255,255,0.6)", 
                    fontSize: 14 
                  }}
                >
                  This panel shows a computed input that would result in the maximum activation of the convolutional filters. It provides an intuitive visualization of the features that each filter is looking for in an image. This panel is only active during training and the states of the activations are a result of continous interpolation between the different steps of the training. 
                </div>
              </div>
               
              <div
                style={{
                  display: "grid",
                  gridTemplateColumns: "repeat(2, minmax(200px, 1fr))",
                  gap: 12,
                  overflowX: "auto",
                  paddingBottom: 4,
                  alignItems: "center",
                }}
              >
                <AppElements.ActivationGrid title="Conv Layer 1" count={32} columns={7} />
                <AppElements.ActivationGrid title="Conv Layer 2" count={15} columns={7} />
              </div>
            </div>

            {/* Activations panel from the user input */}
            <div
              style={{
                background: "rgba(255,255,255,0.035)",
                border: "1px solid rgba(255,255,255,0.06)",
                borderRadius: 16,
                padding: 12,
                display: "flex",
                flexDirection: "column",
                gap: 15
              }}
            >
              <div 
                style={{
                  display: "flex",
                  flexDirection: "column",
                  gap: 2
                }}
              >
                <div 
                  style={{ 
                    color: "rgba(255,255,255,0.9)", 
                    fontSize: 18, 
                    fontWeight: 600 
                  }}
                >
                  Activations on Custom Input
                </div>
                <div 
                  style={{ 
                    color: "rgba(255,255,255,0.6)", 
                    fontSize: 14 
                  }}
                >
                  This panel shows the activations of the convolutional and fully connected layers when the user provided input is passed through the network. It is only active when there is a user input and will update in real time as the user draws on the canvas.
                </div>
              </div>
     
              <div
                style={{
                  display: "grid",
                  gridTemplateColumns: "repeat(2, minmax(200px, 1fr)) min-content",
                  gap: 12,
                  overflowX: "auto",
                  paddingBottom: 4,
                  alignItems: "center",
                }}
              >
                <AppElements.ActivationGrid title="Conv Layer 1" count={31} columns={6} />
                <AppElements.ActivationGrid title="Conv Layer 2" count={15} columns={6} />

                <div
                  style={{
                    display: "flex",
                    flexDirection: "row",
                    gap: 8,
                    alignItems: "center",
                  }}
                >
                  <AppElements.FCGrid title="FC Layer 1" values={Array.from({ length: 64 }, () => 1/64)} count={64} />
                  <AppElements.FCGrid title="FC Layer 2" values={Array.from({ length: 10 }, () => 1/10)} count={10} rowsPerColumn={10} />
                </div>
              </div>
            </div>
          </div>

          {/* Training curves and test set projections */}
          <div style={{ display: "flex", flexDirection: "column", gap: 16 }}>
            <div style={{
              display: "flex", 
              flexDirection: "row",
              width: "100%",
              justifyContent: "space-between"
            }}>

              {/* Loss graphs */}
              <div style={{
                background: "rgba(255,255,255,0.035)",
                border: "1px solid rgba(255,255,255,0.08)",
                borderRadius: 16,
                padding: 12,
                display: "flex",
                flexDirection: "column",
                gap: 10,
                width: "45%"
              }}>
                <div style={{ color: "rgba(255,255,255,0.9)", fontSize: 14, fontWeight: 600 }}>
                  Loss Curves
                </div>
                <ResponsiveContainer width="100%" height={200}>
                  <LineChart>
                    <XAxis
                      dataKey="batch"
                      type="number"
                      domain={[0, trainLossData[trainLossData.length - 1]?.batch ?? 'auto']}
                      label={{ value: "Batch", position: "insideBottom", offset: -2, fill: "rgba(255,255,255,0.5)", fontSize: 11 }}
                      tick={{ fill: "rgba(255,255,255,0.5)", fontSize: 10 }}
                    />
                    <YAxis
                      label={{ value: "Loss", angle: -90, position: "insideLeft", fill: "rgba(255,255,255,0.5)", fontSize: 11 }}
                      tick={{ fill: "rgba(255,255,255,0.5)", fontSize: 10 }}
                    />
                    <Tooltip
                      contentStyle={{ background: "#1e2025", border: "1px solid rgba(255,255,255,0.1)", borderRadius: 8 }}
                      labelStyle={{ color: "rgba(255,255,255,0.6)", fontSize: 12 }}
                      labelFormatter={(val) => `Batch ${val}`}
                      formatter={(val, name) => [typeof val === "number" ? val.toFixed(4) : "", name === "loss" ? "Loss" : "Val Loss"]}
                    />
                    <Legend />
                      <Line type="monotone" dataKey="loss" data={trainLossData} stroke="#cd5ffc" dot={false} strokeWidth={1.5} />
                      <Line
                        type="monotone"
                        dataKey="valAcc"
                        data={valAccData}
                        stroke="#ae0bac"
                        strokeWidth={1.5}
                        dot={{ r: 3, fill: "#f1e1f8", strokeWidth: 1 }}   // large invisible hit area
                        activeDot={{ r: 5, fill: "#f1e1f8" }}
                      />
                  </LineChart>
                </ResponsiveContainer>
              </div>

              {/* Accuracy graphs */}
              <div style={{
                background: "rgba(255,255,255,0.035)",
                border: "1px solid rgba(255,255,255,0.08)",
                borderRadius: 16,
                padding: 12,
                display: "flex",
                flexDirection: "column",
                gap: 10,
                width: "45%"
              }}>
                <div style={{ color: "rgba(255,255,255,0.9)", fontSize: 14, fontWeight: 600 }}>
                  Accuracy Curves
                </div>
                <ResponsiveContainer width="100%" height={200}>
                  <LineChart>
                    <XAxis
                      dataKey="batch"
                      type="number"
                      domain={[0, trainAccData[trainAccData.length - 1]?.batch ?? 'auto']}
                      label={{ value: "Batch", position: "insideBottom", offset: -2, fill: "rgba(255,255,255,0.5)", fontSize: 11 }}
                      tick={{ fill: "rgba(255,255,255,0.5)", fontSize: 10 }}
                    />
                    <YAxis
                      label={{ value: "Accuracy", angle: -90, position: "insideLeft", fill: "rgba(255,255,255,0.5)", fontSize: 11 }}
                      tick={{ fill: "rgba(255,255,255,0.5)", fontSize: 10 }}
                    />
                    <Tooltip
                      contentStyle={{ background: "#1e2025", border: "1px solid rgba(255,255,255,0.1)", borderRadius: 8 }}
                      labelStyle={{ color: "rgba(255,255,255,0.6)", fontSize: 12 }}
                      labelFormatter={(val) => `Batch ${val}`}
                      formatter={(val, name) => [typeof val === "number" ? val.toFixed(4) : "", name === "acc" ? "Accuracy" : "Val Accuracy"]}
                    />
                    <Legend />
                    <Line type="monotone" dataKey="acc" data={trainAccData} stroke="#cd5ffc" dot={false} strokeWidth={1.5} />
                    <Line
                        type="monotone"
                        dataKey="valAcc"
                        data={valAccData}
                        stroke="#ae0bac"
                        strokeWidth={1.5}
                        dot={{ r: 3, fill: "#f1e1f8", strokeWidth: 1 }}   // large invisible hit area
                        activeDot={{ r: 5, fill: "#f1e1f8" }}
                      />
                  </LineChart>
                </ResponsiveContainer>
              </div>
            </div>

            <AppElements.SquarePanel title="Latent Space Projection" subtitle="Projection of the test-set onto a 2 dimensional plane for visualizing the latent space. Colors indicate the label of points. Some representative samples from cluster borders are shown in image format to clarify the spread of data and create a visual flow between neighbor groupings." height={410}>
              <div>Minoxca</div>
            </AppElements.SquarePanel>
          </div>
        </div>
      </div>
    </div>
  );
}
