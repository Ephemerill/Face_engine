import QtQuick
import QtQuick.Controls.Basic
import "."

Item {
    id: page
    signal openPerson(int ident)

    PageHeader {
        id: header
        anchors.left: parent.left
        anchors.right: parent.right
        title: "People"
        subtitle: backend.people.count === 0 ? "Nobody named yet"
                  : backend.people.count + (backend.people.count === 1 ? " person" : " people") + " · profiles keep improving automatically"
    }

    GridView {
        id: grid
        anchors.top: header.bottom
        anchors.left: parent.left
        anchors.right: parent.right
        anchors.bottom: parent.bottom
        anchors.leftMargin: 14
        anchors.rightMargin: 6
        topMargin: 4
        bottomMargin: 20
        clip: true
        model: backend.people
        readonly property int cols: Math.max(1, Math.floor(width / 188))
        cellWidth: Math.floor(width / cols)
        cellHeight: 222
        ScrollBar.vertical: ScrollBar { policy: ScrollBar.AsNeeded }
        add: Transition {
            NumberAnimation { property: "opacity"; from: 0; to: 1; duration: Theme.normal }
            NumberAnimation { property: "scale"; from: 0.9; to: 1; duration: Theme.slow; easing.type: Easing.OutBack }
        }
        displaced: Transition { NumberAnimation { properties: "x,y"; duration: Theme.normal; easing.type: Easing.OutCubic } }

        delegate: Item {
            width: grid.cellWidth
            height: grid.cellHeight
            PersonCard {
                anchors.centerIn: parent
                width: parent.width - 16
                height: parent.height - 16
                name: model.name
                avatar: model.avatar
                tint: model.color
                strength: model.strength
                line1: model.count + (model.count === 1 ? " photo" : " photos")
                line2: "Seen " + model.lastSeen
                onClicked: page.openPerson(model.key)
            }
        }
    }

    EmptyState {
        anchors.centerIn: grid
        visible: backend.people.count === 0
        icon: "people"
        title: "No people yet"
        text: "Name someone from the Live view, or from Unknown people once the engine has grouped their faces."
    }
}
