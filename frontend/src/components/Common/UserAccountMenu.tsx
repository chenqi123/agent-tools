import { useState } from 'react'
import { Menu, MenuItem } from '@mui/material'
import { ChevronDown } from 'lucide-react'

export type UserAccountMenuItem = {
  id: string
  label: string
  onClick: () => void
}

type UserAccountMenuProps = {
  primaryLabel: string
  title?: string
  items: UserAccountMenuItem[]
}

export function UserAccountMenu({ primaryLabel, title, items }: UserAccountMenuProps) {
  const [anchorEl, setAnchorEl] = useState<null | HTMLElement>(null)
  const open = Boolean(anchorEl)

  return (
    <>
      <button
        type="button"
        aria-haspopup="true"
        aria-expanded={open ? 'true' : undefined}
        onClick={e => setAnchorEl(e.currentTarget)}
        title={title ?? primaryLabel}
        className="inline-flex h-10 max-w-[220px] items-center gap-1 rounded-lg border border-[#d7e2f6] bg-white/95 px-3 text-sm font-medium text-[#1f2937] shadow-[0_1px_3px_rgba(15,23,42,0.06)] hover:bg-[#f8fbff] hover:border-[#bfdbfe] transition-colors"
      >
        <span className="truncate">{primaryLabel}</span>
        <ChevronDown className="h-4 w-4 shrink-0 opacity-70" aria-hidden />
      </button>
      <Menu
        anchorEl={anchorEl}
        open={open}
        onClose={() => setAnchorEl(null)}
        anchorOrigin={{ vertical: 'bottom', horizontal: 'right' }}
        transformOrigin={{ vertical: 'top', horizontal: 'right' }}
        slotProps={{ paper: { sx: { mt: 0.5, minWidth: 168 } } }}
      >
        {items.map(item => (
          <MenuItem
            key={item.id}
            onClick={() => {
              setAnchorEl(null)
              item.onClick()
            }}
          >
            {item.label}
          </MenuItem>
        ))}
      </Menu>
    </>
  )
}
