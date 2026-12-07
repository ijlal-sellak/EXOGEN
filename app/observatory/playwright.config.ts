import {defineConfig} from '@playwright/test';
export default defineConfig({
  testDir:'./e2e', fullyParallel:false, workers:1, timeout:45000,
  use:{baseURL:'http://127.0.0.1:5173',viewport:{width:1440,height:1000},
    launchOptions:{executablePath:process.env.EXOGEN_CHROME, args:['--enable-unsafe-swiftshader']}},
  reporter:'list',
});
