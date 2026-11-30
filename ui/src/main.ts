import { createApp } from 'vue'
import './assets/tailwind.css'
import './assets/layout.css'
import './composables/useDarkMode'

import App from './App.vue'
import router from './router'
import { isEmbedded } from './utils/embedded'

// Read ?embedded=1 before the router's first navigation can redirect it away.
isEmbedded()

const app = createApp(App)
app.use(router)
await router.isReady()
app.mount('#app')
