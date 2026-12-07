import {expect,test} from '@playwright/test';

test('archived mission, target resolution and sky controls', async ({page})=>{
  test.setTimeout(70000);
  await page.goto('/',{waitUntil:'domcontentloaded'});
  await expect(page.getByRole('heading',{name:'Mission Control'})).toBeVisible();
  await expect(page.getByText('0.941459 d',{exact:true})).toBeVisible({timeout:20000});
  const search=page.getByRole('searchbox').or(page.getByRole('textbox',{name:'Search astronomical target'}));
  await search.fill('TIC 100100827');
  await page.getByRole('button',{name:'Resolve',exact:true}).click();
  await expect(page.getByRole('button',{name:'Resolve',exact:true})).toBeEnabled();
  await expect(page.getByText('TIC 100100827',{exact:true})).toBeVisible();
  await expect(page.getByRole('heading',{name:'Sky atlas'})).toBeVisible();
  const grid=page.getByRole('button',{name:'Equatorial grid'});
  if (await grid.isEnabled({timeout:15000})) {
    await grid.click();
    await expect(grid).toHaveAttribute('aria-pressed','false');
    await page.getByRole('button',{name:'Zoom in'}).click();
    await expect(page.getByText('1.07°',{exact:true})).toBeVisible();
    await page.getByRole('button',{name:'Reset sky view'}).click();
    await grid.click();
  } else {
    await expect(page.getByRole('img',{name:/Archival DSS2/})).toBeVisible();
  }
  await page.getByText('Advanced settings',{exact:true}).click();
  await expect(page.getByLabel('Max runtime (s)')).toHaveValue('180');
  await page.getByLabel('Max runtime (s)').fill('240');
  await page.getByRole('button',{name:'Reset configuration'}).click();
  await expect(page.getByLabel('Max runtime (s)')).toHaveValue('180');
  await page.getByText('Advanced settings',{exact:true}).click();
  await page.evaluate(()=>window.scrollTo(0,0));
  await page.screenshot({path:'test-results/mission-control.png',fullPage:true});
});

test('science artifacts, workflow evidence, ML and archive', async ({page})=>{
  await page.goto('/laboratory',{waitUntil:'domcontentloaded'});
  await expect(page.getByLabel('Phase-folded transit interactive plot')).toBeVisible({timeout:25000});
  const file = page.waitForEvent('download');
  await page.getByRole('button',{name:'CSV',exact:true}).click();
  expect((await file).suggestedFilename()).toBe('folded-exogen.csv');
  await page.getByRole('button',{name:'BLS periodogram',exact:true}).click();
  await expect(page.getByRole('img',{name:/BLS periodogram/})).toBeVisible();
  await page.screenshot({path:'test-results/scientific-laboratory.png',fullPage:true});
  await page.getByRole('link',{name:'AI Scientist',exact:true}).click();
  await expect(page.getByRole('heading',{name:'Executed workflow'})).toBeVisible();
  await page.getByRole('button',{name:/Scientific policy.*Detect transits/}).click();
  await page.getByRole('button',{name:/E003.*Detect transits/}).click();
  await expect(page.getByText(/"evidence_id": "E003"/).last()).toBeVisible();
  await page.getByRole('link',{name:'Machine Learning',exact:true}).click();
  await expect(page.getByText('87.38%',{exact:true})).toBeVisible();
  await expect(page.getByText('62.27%',{exact:true})).toBeVisible();
  await expect(page.getByText(/No trained V2 model/)).toBeVisible();
  await page.getByRole('link',{name:'Research Archive',exact:true}).click();
  await page.getByLabel('Filter archived investigations').fill('4d17e08aa2df');
  await expect(page.getByRole('row').filter({hasText:'4d17e08aa2df'})).toHaveCount(1);
  await page.getByRole('button',{name:'Artifacts',exact:true}).click();
  await expect(page.getByRole('link',{name:'evidence_ledger.json',exact:true})).toBeVisible();
});
test('mobile controls remain accessible',async({page})=>{
  await page.setViewportSize({width:390,height:844});
  await page.goto('/',{waitUntil:'domcontentloaded'});
  await page.getByRole('button',{name:'Open navigation'}).click();
  await page.getByRole('link',{name:'Sky Explorer',exact:true}).click();
  await expect(page.getByRole('heading',{name:'Sky Explorer',exact:true})).toBeVisible();
  expect(await page.evaluate(()=>document.documentElement.scrollWidth<=window.innerWidth)).toBe(true);
  await page.screenshot({path:'test-results/mobile-sky.png',fullPage:true});
});
test('planetary explorer updates its illustrative orbital phase',async({page})=>{
  await page.goto('/planetary',{waitUntil:'domcontentloaded'});
  await expect(page.getByRole('img',{name:/Illustrative light curve/})).toBeVisible();
  await page.getByRole('slider',{name:'Orbital phase'}).fill('0.276');
  await expect(page.getByLabel('Current orbital phase')).toHaveText('0.276');
  await page.getByRole('button',{name:'Play',exact:true}).click();
  await expect(page.getByRole('button',{name:'Pause',exact:true})).toBeVisible();
});
test('archived science stays available when the survey network is blocked',async({page})=>{
  await page.route('https://alasky.cds.unistra.fr/**',route=>route.abort());
  await page.goto('/',{waitUntil:'domcontentloaded'});
  await expect(page.getByRole('img',{name:/Archival DSS2/})).toBeVisible({timeout:20000});
  await expect(page.getByText('0.941459 d',{exact:true})).toBeVisible();
});
test('automatic selection resets on target change and unavailable data prevents launch',async({page})=>{
  await page.route('**/api/targets/observations?*',async route=>{
    const name=new URL(route.request().url()).searchParams.get('query')!;
    const unavailable=name==='Comparison target';
    await route.fulfill({json:{
      target:{name,tic:null,ra:10,dec:15,source:'test',source_url:'https://example.test'},
      status:unavailable?'no_compatible_product':'available',sectors:[9,36],
      compatible_sectors:unavailable?[]:[9],automatic_sector:unavailable?null:9,
      products:unavailable?[]:[{sector:9,author:'SPOC',cadence_seconds:120,filename:'test.fits'}],
    }});
  });
  await page.goto('/missions',{waitUntil:'domcontentloaded'});
  const sector=page.getByLabel('TESS sector');
  await expect(sector).toHaveValue('');
  await expect(sector.locator('option')).toHaveCount(2);
  await sector.selectOption('9');
  await page.getByLabel('Target name / TIC').fill('Comparison target');
  await expect(sector).toHaveValue('');
  await expect(page.getByText('No compatible SPOC or TESS-SPOC light curve available.')).toBeVisible();
  await expect(page.getByRole('button',{name:'Launch investigation'})).toBeDisabled();
});
test('live investigation launches real EXOGEN engine and streams actual detection',async({page})=>{
  test.skip(process.env.EXOGEN_E2E_LIVE!=='1','Opt-in real engine job');
  test.setTimeout(240000);
  await page.goto('/',{waitUntil:'domcontentloaded'});
  await page.getByText('Advanced settings',{exact:true}).click();
  await page.getByLabel('Max tool calls').fill('4');
  await page.getByRole('button',{name:'Launch investigation'}).click();
  await expect(page.getByRole('button',{name:'Live research'})).toHaveClass(/selected/,{timeout:30000});
  await expect(page.getByText('0.941459 d',{exact:true})).toBeVisible({timeout:150000});
  await expect(page.getByText('Resource budget exhausted',{exact:true}).first()).toBeVisible({timeout:90000});
  await page.evaluate(()=>window.scrollTo(0,0));
  await page.screenshot({path:'test-results/live-investigation.png',fullPage:true});
  await page.getByRole('link',{name:'Scientific Laboratory',exact:true}).click();
  await page.getByRole('button',{name:'BLS periodogram',exact:true}).click();
  await expect(page.getByLabel('BLS periodogram interactive plot')).toBeVisible({timeout:20000});
});
