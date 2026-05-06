import { Environment, Float, PerspectiveCamera } from "@react-three/drei";
import { Canvas, useFrame } from "@react-three/fiber";
import { useRef } from "react";
import * as THREE from "three";

import type { Emotion } from "../lib/types";

type IrisSceneProps = {
  emotion: Emotion;
  speaking: boolean;
  listening: boolean;
};

export function IrisScene({ emotion, speaking, listening }: IrisSceneProps) {
  return (
    <Canvas className="iris-canvas" dpr={[1, 2]} shadows>
      <PerspectiveCamera makeDefault position={[0, 0.12, 6.6]} fov={35} />
      <color attach="background" args={["#0f1215"]} />
      <ambientLight intensity={0.86} />
      <directionalLight position={[4, 5, 4]} intensity={1.65} castShadow />
      <pointLight position={[-3.4, -1, 3]} intensity={2.15} color="#37d8cc" />
      <pointLight position={[3.1, 1.1, 2.4]} intensity={1.8} color="#ff8fb5" />
      <pointLight position={[0, 2.4, 2.4]} intensity={1.1} color="#fff4df" />
      <Float speed={1.15} rotationIntensity={0.08} floatIntensity={0.1}>
        <MinimalIrisFace emotion={emotion} speaking={speaking} listening={listening} />
      </Float>
      <MatrixBase />
      <Environment preset="city" />
    </Canvas>
  );
}

function MinimalIrisFace({ emotion, speaking, listening }: IrisSceneProps) {
  const groupRef = useRef<THREE.Group>(null);
  const mood = listening ? "listening" : emotion;

  useFrame(({ clock, pointer }) => {
    const time = clock.elapsedTime;
    if (groupRef.current) {
      groupRef.current.rotation.y = pointer.x * 0.08 + Math.sin(time * 0.5) * 0.02;
      groupRef.current.rotation.x = -pointer.y * 0.045 + Math.sin(time * 0.38) * 0.014;
    }
  });

  return (
    <group ref={groupRef} position={[0, 0.02, 0]}>
      <MatrixOrb mood={mood} listening={listening} speaking={speaking} />
      <Eye side="left" emotion={emotion} listening={listening} />
      <Eye side="right" emotion={emotion} listening={listening} />
      <MinimalMouth emotion={emotion} speaking={speaking} listening={listening} />
    </group>
  );
}

function MatrixOrb({ mood, listening, speaking }: { mood: Emotion | "listening"; listening: boolean; speaking: boolean }) {
  const pulseRef = useRef<THREE.Mesh>(null);
  const accentColor = accentForMood(mood);

  useFrame(({ clock }) => {
    const time = clock.elapsedTime;
    if (pulseRef.current) {
      const pulse = listening ? 1.025 + Math.sin(time * 4.6) * 0.018 : speaking ? 1.018 + Math.sin(time * 8) * 0.012 : 1;
      pulseRef.current.scale.setScalar(pulse);
    }
  });

  return (
    <group position={[0, -0.04, -0.18]}>
      <mesh ref={pulseRef} scale={[1.72, 1.72, 1.72]}>
        <sphereGeometry args={[1, 96, 64]} />
        <meshBasicMaterial color={accentColor} transparent opacity={0.1} wireframe />
      </mesh>
    </group>
  );
}

function Eye({ side, emotion, listening }: { side: "left" | "right"; emotion: Emotion; listening: boolean }) {
  const groupRef = useRef<THREE.Group>(null);
  const irisRef = useRef<THREE.Group>(null);
  const horizontalPosition = side === "left" ? -0.46 : 0.46;

  useFrame(({ clock, pointer }) => {
    const time = clock.elapsedTime;
    const baseScale = emotion === "happy" ? 0.82 : emotion === "sad" ? 0.68 : emotion === "excited" ? 1.08 : 1;
    const shouldBlink = Math.abs(Math.sin(time * 0.62)) > 0.985 && !listening;
    if (groupRef.current) {
      groupRef.current.scale.y = shouldBlink ? 0.13 : baseScale;
    }
    if (irisRef.current) {
      const thinkingDrift = emotion === "thinking" ? Math.sin(time * 2.7) * 0.055 : 0;
      const curiousLift = emotion === "curious" ? 0.035 : 0;
      const sadDrop = emotion === "sad" ? -0.03 : 0;
      irisRef.current.position.x = THREE.MathUtils.clamp(pointer.x * 0.07 + thinkingDrift, -0.08, 0.08);
      irisRef.current.position.y = THREE.MathUtils.clamp(-pointer.y * 0.045 + curiousLift + sadDrop, -0.055, 0.07);
    }
  });

  return (
    <group ref={groupRef} position={[horizontalPosition, 0.34, 0.68]} scale={[0.98, 1, 1]}>
      <mesh scale={[0.31, 0.17, 0.045]}>
        <sphereGeometry args={[1, 64, 32]} />
        <meshPhysicalMaterial color="#fffaf5" roughness={0.2} metalness={0.02} emissive="#f4ffff" emissiveIntensity={0.08} />
      </mesh>
      <mesh scale={[0.36, 0.2, 0.052]}>
        <torusGeometry args={[1, 0.026, 10, 96]} />
        <meshStandardMaterial color="#5a5364" emissive="#1d2027" emissiveIntensity={0.16} />
      </mesh>
      <group ref={irisRef} position={[0, 0, 0.07]}>
        <mesh scale={[0.135, 0.135, 0.03]}>
          <sphereGeometry args={[1, 48, 32]} />
          <meshStandardMaterial color="#5593a3" roughness={0.16} emissive="#58d5dc" emissiveIntensity={0.32} />
        </mesh>
        <mesh position={[0, 0, 0.04]} scale={[0.064, 0.064, 0.026]}>
          <sphereGeometry args={[1, 32, 24]} />
          <meshStandardMaterial color="#202334" emissive="#15161f" emissiveIntensity={0.25} />
        </mesh>
        <mesh position={[0.044, 0.048, 0.075]} scale={[0.024, 0.024, 0.01]}>
          <sphereGeometry args={[1, 16, 12]} />
          <meshBasicMaterial color="#ffffff" />
        </mesh>
      </group>
    </group>
  );
}

function MinimalMouth({ emotion, speaking, listening }: IrisSceneProps) {
  const barRefs = useRef<Array<THREE.Mesh | null>>([]);
  const mood = listening ? "listening" : emotion;
  const mouthColor = mouthForMood(mood);

  useFrame(({ clock }) => {
    const time = clock.elapsedTime;
    const bars = barRefs.current;
    const activeLevel = speaking ? 0.95 : listening ? 0.32 + Math.sin(time * 4) * 0.06 : emotion === "thinking" ? 0.26 + Math.sin(time * 3) * 0.05 : 0.14;
    const speed = speaking ? 9.4 : listening ? 4.8 : emotion === "thinking" ? 3.4 : 2.0;
    const middleIndex = (bars.length - 1) / 2;

    bars.forEach((bar, barIndex) => {
      if (!bar) {
        return;
      }
      const falloff = 1 - (Math.abs(barIndex - middleIndex) / (middleIndex + 1)) * 0.42;
      const wave = 0.42 + 0.58 * Math.abs(Math.sin(time * speed + barIndex * 0.72));
      const heightScale = 0.32 + activeLevel * wave * falloff * 1.7;
      bar.scale.y = heightScale;
      bar.position.y = (heightScale - 0.32) * 0.035;
    });
  });

  return (
    <group position={[0, -0.5, 0.72]}>
      {Array.from({ length: 9 }, (_unused, barIndex) => {
        const horizontalPosition = (barIndex - 4) * 0.072;
        return (
          <mesh
            ref={(node) => {
              barRefs.current[barIndex] = node;
            }}
            key={barIndex}
            position={[horizontalPosition, 0, 0]}
          >
            <capsuleGeometry args={[0.014, 0.1, 8, 18]} />
            <meshStandardMaterial color={mouthColor} emissive={mouthColor} emissiveIntensity={0.56} roughness={0.2} transparent opacity={0.74} />
          </mesh>
        );
      })}
    </group>
  );
}

function accentForMood(mood: Emotion | "listening") {
  return {
    happy: "#ff9fb9",
    excited: "#ffae78",
    curious: "#37d8cc",
    thinking: "#8fb7ff",
    sad: "#7da5d6",
    listening: "#ff8fb5",
    neutral: "#37d8cc"
  }[mood];
}

function mouthForMood(mood: Emotion | "listening") {
  return {
    happy: "#ff9fb9",
    excited: "#ffad7a",
    curious: "#ff9fb9",
    thinking: "#a9cdee",
    sad: "#97b4d6",
    listening: "#f578a9",
    neutral: "#f6e2ee"
  }[mood];
}

function MatrixBase() {
  const baseRef = useRef<THREE.Group>(null);

  useFrame(({ clock }) => {
    if (baseRef.current) {
      baseRef.current.rotation.y = Math.sin(clock.elapsedTime * 0.22) * 0.035;
    }
  });

  return (
    <group ref={baseRef} position={[0, -1.86, 0]}>
      <gridHelper args={[6.2, 32, "#37d8cc", "#303943"]} />
      <mesh rotation={[-Math.PI / 2, 0, 0]} position={[0, -0.016, 0]} receiveShadow>
        <circleGeometry args={[3.16, 128]} />
        <meshStandardMaterial color="#11151a" transparent opacity={0.78} />
      </mesh>
    </group>
  );
}