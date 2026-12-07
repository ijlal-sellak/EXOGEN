import { Component, type ReactNode } from 'react';
import { AlertTriangle, LoaderCircle } from 'lucide-react';

export function Loading({text = 'Loading observatory data'}: {text?: string}) {
  return <div className="empty" role="status"><LoaderCircle className="spin" size={18}/>{text}</div>;
}
export function Empty({text}: {text: string}) {
  return <div className="empty"><AlertTriangle size={17}/>{text}</div>;
}
export class VisualizationBoundary extends Component<{children: ReactNode; fallback: ReactNode}, {failed: boolean}> {
  state = {failed:false};
  static getDerivedStateFromError() { return {failed:true}; }
  render() { return this.state.failed ? this.props.fallback : this.props.children; }
}
export function Logo() {
  return <svg className="logo-mark" viewBox="0 0 40 40" aria-hidden="true">
    <circle cx="20" cy="20" r="10" fill="#141E40" stroke="#7990FF" strokeWidth="1.5"/>
    <ellipse cx="20" cy="20" rx="18" ry="7" transform="rotate(-40 20 20)" fill="none" stroke="#7084FF" strokeWidth="1.5"/>
    <path d="M20 15v10m-5-5h10" stroke="#B9C6FF" strokeWidth="1.1"/>
    <circle cx="33" cy="10" r="2.5" fill="#9AABFF"/><circle cx="8" cy="29" r="1.5" fill="#6EE1FF"/>
  </svg>;
}
