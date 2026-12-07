declare module 'aladin-lite' {
  const atlas: unknown;
  export default atlas;
}
declare module 'plotly.js-dist-min' {
  const plotly: {
    react: (node: HTMLElement, data: object[], layout: object, config: object) => Promise<HTMLElement>;
    purge: (node: HTMLElement) => void;
    relayout: (node: HTMLElement, dimensions: Record<string, unknown>) => Promise<unknown>;
    downloadImage: (node: HTMLElement, options: object) => Promise<string>;
    Plots: {resize: (node: HTMLElement) => void};
  };
  export default plotly;
}
