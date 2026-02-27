import { useState } from "react";
import { LineChart, Line, XAxis, YAxis, Tooltip, ResponsiveContainer } from 'recharts';

// @ts-ignore
import { startTraining } from "./model/nn.js";

import * as AppElements from "./app_elements.tsx";

export default function App() {
  // Defining CNN training control and tracking state variables
  const [training, setTraining] = useState(false);
  const [trainLossData, setTrainLossData] = useState<{batch: number, loss: number}[]>([]);
  const [valLossData, setValLossData] = useState<{epoch: number, loss: number}[]>([]);
  const [trainAccData, setTrainAccData] = useState<{batch: number, loss: number}[]>([]);
  const [valAccData, setValAccData] = useState<{epoch: number, loss: number}[]>([]);

  // Assyncronous function to handle training when training button is clicked
  async function handleTrain() {
    setTraining(true);
    setTrainLossData([]);
    setValLossData([]);

    // Start training process and wait (within the function) until it finishes
    await startTraining(
      (batch: number, loss: number) => {
        setTrainLossData(prev => [...prev, { batch, loss }]);
      },
      (epoch: number, loss: number) => {
        setValLossData(prev => [...prev, { epoch, loss }]);
      }
    );
    setTraining(false);
  }

  // Defining the hyperparameter sliders
  const [sliders, setSliders] = useState<AppElements.SliderSpec[]>(
    [
      { key: "stride", label: "Stride", min: 1, max: 5, step: 1, value: 1 },
      { key: "padding", label: "Padding", min: 0, max: 4, step: 1, value: 1 },
      { key: "kernel", label: "Kernel Size", min: 2, max: 7, step: 1, value: 3 },
      { key: "filters1", label: "Conv. 1 Number of Filters", min: 8, max: 32, step: 8, value: 16 },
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
            <button
              // onClick={training? stopTraining : handleTrain }
              onClick={handleTrain}
              // disabled={training}
              style={{
                width: 50,
                height: 50,
                padding: "10px 24px",
                // background: training ? "rgba(205,95,252,0.6)" : "#cd5ffc",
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
              {training ? "\u00A0▌▌" : "▶︎"}
              </span>
            </button>
            <span
              style={{
                marginTop: 8,
                fontSize: 12,
                color: "#ffffff"
              }}
            >
              # Epochs
            </span>
          </div>

          {/* Hyperparameters */}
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

        {/* Main layout: 15 / 50 / 35 */}
        <div
          style={{
            display: "grid",
            gridTemplateColumns: "15fr 45fr 40fr",
            gap: 16,
            alignItems: "start",
          }}
        >
          {/* Left column (2 rows) */}
          <div style={{ display: "flex", flexDirection: "column", gap: 16 }}>
            <AppElements.SquarePanel title="Dataset" subtitle="Choose a dataset to train your CNN on." height={313}>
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

          <div
            style={{
              display: "flex",
              flexDirection: "column",
              gap: 17
            }}
          >
            {/* Middle column: layer subcolumns */}
            <div
              style={{
                width: "97%",
                background: "rgba(255,255,255,0.035)",
                border: "1px solid rgba(255,255,255,0.06)",
                borderRadius: 16,
                padding: 12,
              }}
            >
              <div
                style={{
                  color: "rgba(255,255,255,0.85)",
                  fontSize: 18,
                  fontWeight: 700,
                  marginBottom: 10,
                }}
              >
                Activation Maps of Convolutional Layers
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

            {/* Middle column: layer subcolumns */}
            <div
              style={{
                background: "rgba(255,255,255,0.035)",
                border: "1px solid rgba(255,255,255,0.06)",
                borderRadius: 16,
                padding: 12,
              }}
            >
              <div
                style={{
                  color: "rgba(255,255,255,0.85)",
                  fontSize: 18,
                  fontWeight: 700,
                  marginBottom: 10,
                }}
              >
                Activations on Custom Input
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

          {/* Right column: UMAP big square */}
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
                  <LineChart data={trainLossData}>
                    <XAxis
                      dataKey="batch"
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
                      formatter={(val) => [typeof val === "number" ? val.toFixed(4) : "", "Loss"]}
                    />
                    <Line type="monotone" dataKey="loss" stroke="#cd5ffc" dot={false} strokeWidth={1.5} />
                  </LineChart>
                </ResponsiveContainer>
              </div>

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
                  Accuracy Curves
                </div>
                <ResponsiveContainer width="100%" height={200}>
                  <LineChart data={trainLossData}>
                    <XAxis
                      dataKey="batch"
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
                      formatter={(val) => [typeof val === "number" ? val.toFixed(4) : "", "Loss"]}
                    />
                    <Line type="monotone" dataKey="loss" stroke="#cd5ffc" dot={false} strokeWidth={1.5} />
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
