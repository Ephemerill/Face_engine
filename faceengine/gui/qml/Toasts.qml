import QtQuick
import QtQuick.Effects
import "."

// Notification pills stacking at the bottom centre; slide + fade in, auto-dismiss.
Item {
    id: t
    width: 520
    height: 200

    ListModel { id: items }
    function push(text, kind) {
        items.append({ text: text, kind: kind, born: Date.now() })
        if (items.count > 3) items.remove(0)
    }
    Timer {
        interval: 250; repeat: true; running: items.count > 0
        onTriggered: {
            for (var i = items.count - 1; i >= 0; i--)
                if (Date.now() - items.get(i).born > 3800) items.remove(i)
        }
    }

    ListView {
        anchors.fill: parent
        model: items
        verticalLayoutDirection: ListView.BottomToTop
        spacing: 8
        interactive: false
        add: Transition {
            NumberAnimation { property: "opacity"; from: 0; to: 1; duration: 200 }
            NumberAnimation { property: "y"; from: t.height; duration: 320; easing.type: Easing.OutCubic }
        }
        remove: Transition { NumberAnimation { property: "opacity"; to: 0; duration: 220 } }
        displaced: Transition { NumberAnimation { property: "y"; duration: 260; easing.type: Easing.OutCubic } }
        delegate: Item {
            width: t.width
            height: 40
            Item {
                anchors.horizontalCenter: parent.horizontalCenter
                width: row.implicitWidth + 30
                height: 38
                RectangularShadow { anchors.fill: pill; radius: pill.radius; blur: 18; offset.y: 5; color: Theme.shadow }
                Rectangle {
                    id: pill
                    anchors.fill: parent
                    radius: 19
                    color: Theme.dark ? "#3A3A3F" : "#FFFFFF"
                    border.width: 0.5
                    border.color: Theme.hairline
                }
                Row {
                    id: row
                    anchors.centerIn: parent
                    spacing: 9
                    Icon {
                        name: model.kind === "success" ? "sparkle" : "check"
                        size: 16
                        color: model.kind === "success" ? Theme.orange : Theme.green
                        anchors.verticalCenter: parent.verticalCenter
                    }
                    Text {
                        text: model.text
                        font.family: Theme.font; font.pixelSize: 13; font.weight: Font.Medium
                        color: Theme.text
                        anchors.verticalCenter: parent.verticalCenter
                    }
                }
            }
        }
    }
}
