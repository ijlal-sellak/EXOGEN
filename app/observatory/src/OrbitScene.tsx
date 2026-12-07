import {Canvas} from '@react-three/fiber';
import {OrbitControls} from '@react-three/drei';
import {useMemo} from 'react';
import {BufferGeometry, Vector3} from 'three';

const radius = 3.3;
export default function OrbitScene({phase}:{phase:number}) {
  const trajectory=useMemo(()=>new BufferGeometry().setFromPoints(Array.from({length:129},(_,i)=>{
    const a=i*Math.PI/64;return new Vector3(radius*Math.sin(a),0,radius*Math.cos(a));
  })),[]);
  const angle=phase*Math.PI*2;
  return <Canvas camera={{position:[0,4.2,9],fov:43}} dpr={[1,1.5]} gl={{antialias:true}}>
    <color attach="background" args={['#080e19']}/>
    <ambientLight intensity={.8}/><pointLight intensity={65} position={[0,0,0]} color="#f9c483"/>
    <mesh><sphereGeometry args={[.92,48,32]}/>
      <shaderMaterial uniforms={{}} vertexShader={`varying vec3 pos;
        void main(){pos=position;gl_Position=projectionMatrix*modelViewMatrix*vec4(position,1.0);}`}
        fragmentShader={`varying vec3 pos;void main(){
          float granulation=sin(37.0*pos.x+sin(22.0*pos.z))*sin(38.0*pos.y+cos(19.0*pos.z));
          vec3 c=mix(vec3(.83,.30,.10),vec3(1.0,.83,.43),.7+.2*granulation);
          gl_FragColor=vec4(c,1.0);}`}/>
    </mesh>
    <lineLoop geometry={trajectory}><lineBasicMaterial color="#51698d"/></lineLoop>
    <mesh position={[radius*Math.sin(angle),0,radius*Math.cos(angle)]}>
      <sphereGeometry args={[.24,32,24]}/><meshStandardMaterial color="#5584b4" roughness={.7}/></mesh>
    <OrbitControls target={[0,0,0]} minDistance={4} maxDistance={18} enablePan={false}/>
  </Canvas>;
}
