import { Button as ButtonPrimitive } from "@base-ui/react/button"
import { cva, type VariantProps } from "class-variance-authority"
import { cn } from "cn"

// Linked rules: every button is a block with a body. Solid = the main action, bordered = other
// actions, tinted = quiet actions. A button that can't be used yet is dashed and striped.
const buttonVariants = cva(
  "group/button inline-flex shrink-0 items-center justify-center rounded-lg border-[1.5px] bg-clip-padding text-sm font-semibold whitespace-nowrap transition-[background-color,border-color,color,box-shadow] outline-none select-none focus-visible:ring-3 focus-visible:ring-ring/40 active:not-aria-[haspopup]:translate-y-px disabled:pointer-events-none disabled:cursor-not-allowed disabled:border-dashed disabled:border-input disabled:bg-transparent disabled:text-muted-foreground disabled:shadow-none disabled:[background-image:repeating-linear-gradient(140deg,transparent_0_5px,var(--secondary)_5px_8px)] aria-invalid:border-destructive aria-invalid:ring-3 aria-invalid:ring-destructive/20 [&_svg]:pointer-events-none [&_svg]:shrink-0 [&_svg:not([class*='size-'])]:size-4",
  {
    variants: {
      variant: {
        default: "border-primary bg-primary text-primary-foreground hover:border-primary/85 hover:bg-primary/85",
        outline:
          "border-foreground bg-card text-foreground hover:bg-secondary aria-expanded:bg-secondary",
        secondary:
          "border-secondary bg-secondary text-secondary-foreground hover:bg-[color-mix(in_oklch,var(--secondary),var(--foreground)_8%)] aria-expanded:bg-[color-mix(in_oklch,var(--secondary),var(--foreground)_8%)]",
        // Only for icon buttons and menu rows that sit inside a toolbar; anything with words is secondary.
        ghost:
          "border-transparent text-foreground hover:bg-secondary aria-expanded:bg-secondary disabled:border-transparent disabled:bg-none",
        destructive:
          "border-destructive bg-card text-destructive hover:bg-destructive-soft focus-visible:ring-destructive/30",
        link: "h-auto! border-transparent px-0! text-link underline decoration-[1.5px] underline-offset-3 hover:decoration-2 disabled:border-transparent disabled:bg-none",
      },
      size: {
        default:
          "min-h-10 gap-1.5 px-4 py-1.5 has-data-[icon=inline-end]:pr-3 has-data-[icon=inline-start]:pl-3",
        xs: "min-h-7 gap-1 rounded-md px-2.5 text-xs has-data-[icon=inline-end]:pr-2 has-data-[icon=inline-start]:pl-2 [&_svg:not([class*='size-'])]:size-3",
        sm: "min-h-9 gap-1 px-3 py-1 has-data-[icon=inline-end]:pr-2.5 has-data-[icon=inline-start]:pl-2.5",
        lg: "min-h-11 gap-1.5 px-5 py-2 text-[15px] has-data-[icon=inline-end]:pr-4 has-data-[icon=inline-start]:pl-4",
        icon: "size-10",
        "icon-xs": "size-7 rounded-md [&_svg:not([class*='size-'])]:size-3",
        "icon-sm": "size-9",
        "icon-lg": "size-11",
      },
    },
    defaultVariants: {
      variant: "default",
      size: "default",
    },
  }
)

function Button({
  className,
  variant = "default",
  size = "default",
  ...props
}: ButtonPrimitive.Props & VariantProps<typeof buttonVariants>) {
  return (
    <ButtonPrimitive
      data-slot="button"
      className={cn(buttonVariants({ variant, size, className }))}
      {...props}
    />
  )
}

export { Button, buttonVariants }
