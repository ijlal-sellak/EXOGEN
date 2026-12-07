import {describe, expect, it} from 'vitest';
import {artifact, defaultConfig, numeric, terminal, title} from './api';

describe('observatory screen state',()=>{
  it('preserves unknown measurements and the distinction between active and terminal jobs',()=>{
    expect(numeric(undefined)).toBe('Unavailable');
    expect(numeric(0)).toBe('0');
    expect(terminal({id:'a',status:'cancelling',can_resume:false})).toBe(false);
    expect(terminal({id:'a',status:'cancelled',can_resume:true})).toBe(true);
  });
  it('labels actual engine statuses and encodes artifact URL components',()=>{
    expect(title('planet_like_candidate')).toBe('Planet like candidate');
    expect(artifact('session','test #.png')).toBe('/api/sessions/session/artifacts/test%20%23.png');
    expect(defaultConfig.reference).toBe(false);
  });
});
