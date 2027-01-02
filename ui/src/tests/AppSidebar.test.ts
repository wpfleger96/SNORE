import { describe, expect, it, vi } from 'vitest'
import { mount } from '@vue/test-utils'
import { ref } from 'vue'

vi.mock('vue-router', () => ({ useRouter: () => ({ push: vi.fn() }) }))
vi.mock('@/composables/useAuth')
vi.mock('@/api/me', () => ({ getMe: vi.fn() }))

import AppSidebar from '@/components/AppSidebar.vue'
import { useAuth } from '@/composables/useAuth'
import { makeAuthMock } from './helpers/mockUseAuth'

function mountSidebar(canWrite: boolean) {
    vi.mocked(useAuth).mockReturnValue(
        makeAuthMock({ isAuthenticated: ref(true), canWrite: ref(canWrite) }) as ReturnType<
            typeof useAuth
        >,
    )
    return mount(AppSidebar, {
        global: {
            stubs: {
                RouterLink: { props: ['to'], template: '<a :data-to="to"><slot /></a>' },
            },
        },
    })
}

describe('AppSidebar', () => {
    it('test_read_only_account_has_no_validation_link', () => {
        expect(mountSidebar(false).find('[data-to="/validation"]').exists()).toBe(false)
    })

    it('test_writable_account_has_validation_link', () => {
        expect(mountSidebar(true).find('[data-to="/validation"]').exists()).toBe(true)
    })
})
